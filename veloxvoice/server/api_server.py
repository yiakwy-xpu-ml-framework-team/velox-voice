"""SGLang-Omni-compatible ASR API.

Routes
------
* ``GET  /``                                redirect to OpenAPI docs
* ``GET  /docs``                            Swagger UI
* ``GET  /client``                          optional browser test client
* ``GET  /openapi.json``                    machine-readable API schema
* ``GET  /health``                          health testing
* ``GET  /v1/models``                       model list
* ``POST /v1/audio/transcriptions``         multipart transcription/SSE
* ``POST /v1/audio/uploads``                upload-only staging
* ``WS   /v1/audio/ws``                     websocket streaming transcription
"""

from __future__ import annotations

import argparse
import os
import asyncio
import hashlib
import json
import math
import re
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)

from ..api import TranscriptionResult, Velox

SAMPLE_RATE = 16000

UPLOAD_DIR = Path("logs/user_data")
TRANSCRIPTION_RESPONSE_FORMATS = frozenset(
    {"json", "text", "verbose_json", "srt", "vtt"}
)
STREAMING_RESPONSE_FORMATS = frozenset({"json", "text"})


def _safe_filename(filename: str | None, fallback: str = "upload.wav") -> str:
    name = Path(filename or fallback).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return name or fallback


def _save_upload(data: bytes, filename: str | None, upload_dir: Path) -> Path:
    """Persist an uploaded audio file under logs/user_data/YYYYMMDD/."""
    day_dir = upload_dir / time.strftime("%Y%m%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%H%M%S")
    path = day_dir / f"{stamp}_{uuid4().hex[:8]}_{_safe_filename(filename)}"
    path.write_bytes(data)
    return path


def _write_result_metadata(path: Path, result: TranscriptionResult) -> None:
    metadata = path.with_suffix(path.suffix + ".json")
    metadata.write_text(
        json.dumps(result.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _decode_audio_bytes(data: bytes, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".upload") as tmp:
        tmp.write(data)
        tmp.flush()
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                tmp.name,
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-f",
                "f32le",
                "-",
            ],
            stdout=subprocess.PIPE,
            check=True,
        )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def _offset_spans(spans: list[list[int]], frame_offset: int) -> list[list[int]]:
    return [[a + frame_offset, b + frame_offset] for a, b in spans]


def _join_text(parts: list[str]) -> str:
    """Join ASR pools without inserting spaces between CJK tokens."""
    out = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if not out:
            out = part
        elif out[-1].isspace() or part[0].isspace():
            out += part
        elif any(0x4E00 <= ord(ch) <= 0x9FFF for ch in (out[-1], part[0])):
            out += part
        else:
            out += " " + part
    return out


def _duration_usage(audio_seconds: float) -> dict[str, Any] | None:
    if audio_seconds <= 0:
        return None
    return {"type": "duration", "seconds": math.ceil(audio_seconds)}


def _format_subtitle_timestamp(
    seconds: float, *, always_hours: bool, decimal: str
) -> str:
    milliseconds = round(max(0.0, seconds) * 1000.0)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    hours_text = f"{hours:02d}:" if always_hours or hours else ""
    return f"{hours_text}{minutes:02d}:{secs:02d}{decimal}{milliseconds:03d}"


def _subtitle_text(text: str) -> str:
    return text.strip().replace("-->", "->")


def _segments_for_result(result: TranscriptionResult) -> list[dict[str, Any]]:
    return [
        {
            "id": 0,
            "start": 0.0,
            "end": max(0.0, result.audio_seconds),
            "text": result.text,
        }
    ]


def _transcription_response(
    result: TranscriptionResult, response_format: str, language: str | None = None
) -> Response:

    result.text = result.text.strip()
    response_format = response_format.lower()

    if response_format == "text":
        return PlainTextResponse(result.text, media_type="text/plain; charset=utf-8")

    if response_format == "srt":
        segment = _segments_for_result(result)[0]

        start = _format_subtitle_timestamp(
            segment["start"], always_hours=True, decimal=","
        )

        end = _format_subtitle_timestamp(segment["end"], always_hours=True, decimal=",")
        content = f"1\n{start} --> {end}\n{_subtitle_text(result.text)}\n\n"

        return PlainTextResponse(
            content, media_type="application/x-subrip; charset=utf-8"
        )

    if response_format == "vtt":
        segment = _segments_for_result(result)[0]

        start = _format_subtitle_timestamp(
            segment["start"], always_hours=False, decimal="."
        )

        end = _format_subtitle_timestamp(
            segment["end"], always_hours=False, decimal="."
        )

        content = "WEBVTT\n\n" f"{start} --> {end}\n{_subtitle_text(result.text)}\n\n"

        return PlainTextResponse(content, media_type="text/vtt; charset=utf-8")

    usage = _duration_usage(result.audio_seconds)
    if response_format == "verbose_json":
        payload: dict[str, Any] = {
            "task": "transcribe",
            "text": result.text,
            "segments": _segments_for_result(result),
        }

        if language is not None:
            payload["language"] = language
        if result.audio_seconds > 0:
            payload["duration"] = result.audio_seconds
        if usage is not None:
            payload["usage"] = usage

        return JSONResponse(payload)

    payload = {"text": result.text}

    if result.audio_seconds > 0:
        payload["audio_seconds"] = result.audio_seconds
        payload["elapsed_seconds"] = result.elapsed_seconds
        payload["rtf"] = result.rtf
    if usage is not None:
        payload["usage"] = usage
    return JSONResponse(payload)


class _AudioStreamSession:
    """Decode a live audio stream and transcribe it in large pooled chunks.

    Incoming audio bytes are fed to stdin while decoded PCM is consumed from stdout.
    A full pool is transcribed while the client can continue uploading the remainder.
    """

    def __init__(
        self,
        vx: Velox,
        pool_seconds: float,
        input_format: str = "auto",
        sample_rate: int = SAMPLE_RATE,
        audio_path: Path | None = None,
        first_pool_seconds: float = 1.0,
        decode: str | None = None,
    ) -> None:
        self.vx = vx
        self.decode = decode

        self.pool_samples = max(1600, int(pool_seconds * sample_rate))

        self.first_pool_samples = max(
            1600, int(min(first_pool_seconds, pool_seconds) * sample_rate)
        )

        self._next_pool_samples = self.first_pool_samples

        self.input_format = input_format

        self.sample_rate = sample_rate

        self.audio_path = audio_path

        self.proc: asyncio.subprocess.Process | None = None

        self._pcm_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

        self._input_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=64)

        self._reader_task: asyncio.Task | None = None

        self._writer_task: asyncio.Task | None = None

        self._audio_file = None

        self._buffer = bytearray()

        self._closed = False

    async def start(self) -> None:
        if self.audio_path is not None:
            self.audio_path.parent.mkdir(parents=True, exist_ok=True)
            self._audio_file = self.audio_path.open("wb")

        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]

        if self.input_format != "auto":
            cmd += ["-f", self.input_format]
            if self.input_format in {"s16le", "f32le", "s24le", "s32le"}:
                cmd += ["-ar", str(self.sample_rate), "-ac", "1"]

        cmd += [
            "-i",
            "pipe:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(self.sample_rate),
            "-f",
            "f32le",
            "-",
        ]

        self.proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )

        # NOTE (yiakwy) : transcribing coroutine
        self._reader_task = asyncio.create_task(self._read_pcm())

        # NOTE (yiakwy) : reading audio coroutine
        self._writer_task = asyncio.create_task(self._write_stdin())

    async def write(self, data: bytes) -> None:
        if not self._writer_task or self._writer_task.done():
            raise RuntimeError("stream is not started")
        await self._input_queue.put(data)

    async def _write_stdin(self) -> None:
        if not self.proc or not self.proc.stdin:
            return
        stdin = self.proc.stdin
        try:
            while True:
                data = await self._input_queue.get()
                if data is None:
                    break
                if self._audio_file is not None:
                    self._audio_file.write(data)
                stdin.write(data)
                await stdin.drain()
        except Exception:
            pass
        finally:
            if stdin and not stdin.is_closing():
                stdin.close()

    async def finish(self) -> None:
        if self._audio_file is not None:
            self._audio_file.close()
            self._audio_file = None

        if self._writer_task is not None and not self._writer_task.done():
            try:
                await self._input_queue.put(None)
                await self._writer_task
            except Exception:
                pass

        if self.proc and self.proc.stdin and not self.proc.stdin.is_closing():
            self.proc.stdin.close()
            try:
                await asyncio.wait_for(self.proc.stdin.wait_closed(), 5.0)
            except Exception:
                pass

        try:
            await asyncio.wait_for(self.proc.wait(), 15.0)
        except Exception:
            await self.close()
        await self._reader_task

    async def close(self) -> None:
        if self._closed:
            return

        self._closed = True
        if self._audio_file is not None:
            self._audio_file.close()
            self._audio_file = None

        if self._writer_task is not None and not self._writer_task.done():
            self._writer_task.cancel()
            try:
                await self._writer_task
            except Exception:
                pass

        if self.proc and self.proc.stdin and not self.proc.stdin.is_closing():
            self.proc.stdin.close()

        if self.proc and self.proc.returncode is None:
            self.proc.kill()
            await self.proc.wait()

        if self._reader_task is not None:
            await self._reader_task

    async def _read_pcm(self) -> None:
        assert self.proc and self.proc.stdout
        try:
            while True:
                chunk = await self.proc.stdout.read(65536)
                if not chunk:
                    break
                await self._pcm_queue.put(chunk)
        except Exception:
            pass
        finally:
            await self._pcm_queue.put(None)

    async def iter_results(self) -> AsyncIterator[tuple[TranscriptionResult, bool]]:
        """Yield a short first pool, then regular pools and one aggregate final."""
        results: list[TranscriptionResult] = []
        sample_offset = 0
        frame_offset = 0

        while True:
            chunk = await self._pcm_queue.get()

            if chunk is None:
                break

            self._buffer.extend(chunk)

            target_samples = self._next_pool_samples
            while len(self._buffer) >= target_samples * 4:
                raw = bytes(self._buffer[: target_samples * 4])

                del self._buffer[: target_samples * 4]

                pcm = np.frombuffer(raw, dtype=np.float32)

                result = await asyncio.to_thread(self.vx.transcribe_pcm, pcm, decode=self.decode)

                result.spans = _offset_spans(result.spans, frame_offset)
                results.append(result)
                sample_offset += pcm.size
                frame_offset = int(round(sample_offset / (self.sample_rate / 100)))
                self._next_pool_samples = self.pool_samples
                target_samples = self.pool_samples

                yield result, False

        if self._buffer:
            actual_samples = len(self._buffer) // 4
            pcm = np.frombuffer(bytes(self._buffer), dtype=np.float32)
            target_samples = self._next_pool_samples
            if pcm.size < target_samples:
                # Keep the final pool graph-shape stable with the warm pool.
                pcm = np.pad(pcm, (0, target_samples - pcm.size))

            result = await asyncio.to_thread(self.vx.transcribe_pcm, pcm, decode=self.decode)

            result.audio_seconds = actual_samples / self.sample_rate
            result.spans = _offset_spans(result.spans, frame_offset)
            results.append(result)
            sample_offset += actual_samples
            frame_offset = int(round(sample_offset / (self.sample_rate / 100)))
            self._next_pool_samples = self.pool_samples

            yield result, False

            self._buffer.clear()

        yield TranscriptionResult(
            text=_join_text([r.text for r in results]),
            ids=[t for r in results for t in r.ids],
            spans=[span for r in results for span in r.spans],
            audio_seconds=sum(r.audio_seconds for r in results),
            elapsed_seconds=sum(r.elapsed_seconds for r in results),
        ), bool(results)


# TODO (yiakwy) : move api and test server to different files
def _music_warmup_by_model(model, device):
    """Trigger cuDNN/allocator warmup for the music recognition AND prime the
    AR decode path (grammar FSM tables + weight pack + CUDA-graph capture).

    Without the decode warmup the first real request pays the one-time
    ``build_grammar_tables`` cost (~8 s) plus the graph capture."""
    import torch as _t

    dummy = _t.zeros(1, int(model.cfg.input_audio_length * 24000), device=device)
    with _t.inference_mode():
        mem = model.encode(dummy)
        try:
            from veloxvoice.models.sheetsage.v2 import api as sheetsage_api
            from veloxvoice.stream.grammar_ar_decode import FULL_TASK_PROMPTS

            prompts = model.tokenizer.normalize_prompts(FULL_TASK_PROMPTS)
            if sheetsage_api._decode_engine() == "pipeline" \
                    and getattr(model, "_graphed", None) is not None:
                from veloxvoice.models.sheetsage.v2.step_pipeline import (
                    transcribe_window_multi)

                transcribe_window_multi(model, dummy, prompts, 8, memory=mem)
            else:
                from veloxvoice.stream.grammar_ar_decode import (
                    build_grammar_tables)

                build_grammar_tables(model.tokenizer, prompts, str(device))
        except Exception:
            pass
    _t.cuda.synchronize()


def create_app(
    model_dir: str | Path | None = None,
    device: str = "cuda",
    precision: str = "bf16",
    enable_graphs: bool = True,
    pool_seconds: float = 20.0,
    upload_dir: str | Path = UPLOAD_DIR,
    music_model_dir: str | Path | None = None,
    base_model_dir: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(title="VeloxVoice ASR", version="0.1.0")
    _model_root = model_dir or music_model_dir or "veloxvoice"
    app.state.model_name = Path(_model_root).name
    app.state.uploads = {}
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # ASR is optional: a music-only server passes model_dir=None and loads
    # SheetSage2 below. Velox.load forwards base_model_dir so a SheetSage2
    # checkpoint can also be passed directly as model_dir.
    vx = None
    if model_dir:
        vx = Velox.load(
            model_dir,
            backend="torch",
            device=device,
            native_kernels=True,
            kernel_precision=precision,
            enable_graphs=enable_graphs,
            base_model_dir=str(base_model_dir) if base_model_dir else "",
        )
    upload_dir = Path(upload_dir)
    is_music = vx is not None and getattr(vx, "kind", "") == "sheetsage2"

    # music recognition: load SheetSage2 + MERT-v2 in addition to ASR
    model_music = None
    if music_model_dir and base_model_dir:
        from veloxvoice.models.sheetsage.v2 import api as sheetsage_api

        model_music = sheetsage_api.load_model(
            str(music_model_dir), str(base_model_dir), "bf16", device)
        print(f"[VeloxVoice] music model loaded: {music_model_dir}")
    elif is_music:
        # model_dir was itself a SheetSage2 checkpoint; reuse what Velox.load
        # already built instead of loading the weights twice.
        model_music = getattr(vx, "_music_model", None)
    has_music = model_music is not None
    if vx is None and not has_music:
        raise ValueError(
            "create_app needs either an ASR model_dir or "
            "(music_model_dir + base_model_dir)"
        )

    async def _do_music_transcribe(audio_path: str, out_dir: Path,
                                   audio_source=None):
        from veloxvoice.models.sheetsage.v2 import api as sheetsage_api

        # Keep audio I/O preparation off the event loop; pass the shared
        # 24 kHz view as PCM to the unchanged SheetSage2 API.
        target = audio_path
        if audio_source is not None:
            target = await asyncio.to_thread(audio_source.torch_mono, 24000)
        return await asyncio.to_thread(
            sheetsage_api.transcribe, model_music, target,
            output_dir=str(out_dir), serving=True)

    @app.on_event("startup")
    async def _startup() -> None:
        if vx is not None and hasattr(vx, "warmup"):
            await asyncio.to_thread(
                lambda: vx.warmup((0.5, 1.0, 5.0, 10.0, pool_seconds, 30.0))
            )
        if has_music:
            # Warm up before accepting requests: the first real transcription
            # otherwise pays the JIT/capture cost (observed 6-29 s) and looks
            # like a stalled progress bar.
            await asyncio.to_thread(
                lambda: _music_warmup_by_model(model_music, device)
            )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "healthy", "running": True}

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "ok": True,
            "device": getattr(getattr(vx, "platform", None), "device", device),
            "precision": getattr(vx, "precision", precision),
            "graphs": getattr(vx, "enable_graphs", enable_graphs),
            "pool_seconds": pool_seconds,
            "asr": vx is not None,
            "music": has_music,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        model_name = app.state.model_name
        return {
            "object": "list",
            "data": [
                {
                    "id": model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "veloxvoice",
                    "root": model_name,
                }
            ],
        }

    @app.post("/v1/audio/translations")
    async def translate_audio() -> None:
        raise HTTPException(
            status_code=400,
            detail="VeloxVoice does not support audio translation",
        )

    @app.post("/v1/audio/uploads")
    async def upload_audio(file: UploadFile = File(...)) -> JSONResponse:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty")
        audio_path = await asyncio.to_thread(
            _save_upload, data, file.filename, upload_dir
        )
        upload_id = uuid4().hex
        app.state.uploads[upload_id] = audio_path
        return JSONResponse(
            {
                "id": upload_id,
                "filename": file.filename,
                "audio_path": str(audio_path),
                "size": len(data),
            }
        )

    _has_asr = hasattr(vx, "warmup")  # VeloxMusic skips Velox.__init__

    if _has_asr:
      @app.post("/v1/audio/transcriptions")
      async def transcribe_file(
        file: UploadFile | None = File(default=None),
        audio_id: str | None = Form(default=None),
        model: str | None = Form(default=None),
        language: str | None = Form(default=None),
        prompt: str | None = Form(default=None),
        response_format: str = Form(default="json"),
        temperature: float | None = Form(default=None, ge=0.0, le=2.0),
        repetition_penalty: float | None = Form(default=None, gt=0.0),
        max_new_tokens: int | None = Form(default=None, ge=1),
        stream: bool = Form(default=False),
        rescore: bool | None = Form(default=None),
    ) -> Response:
        decode = None if rescore is None else ("att_rescore" if rescore else "greedy")
        response_format = response_format.strip().lower()
        if stream:
            if response_format not in STREAMING_RESPONSE_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "stream=true supports only response_format 'json' or "
                        f"'text', got {response_format!r}"
                    ),
                )
        elif response_format not in TRANSCRIPTION_RESPONSE_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Unsupported response_format for "
                    f"/v1/audio/transcriptions: {response_format!r}"
                ),
            )

        if file is not None:
            data = await file.read()
            if not data:
                raise HTTPException(
                    status_code=400, detail="Uploaded audio file is empty"
                )
            audio_path = await asyncio.to_thread(
                _save_upload, data, file.filename, upload_dir
            )
            upload_id = uuid4().hex
            app.state.uploads[upload_id] = audio_path
        elif audio_id is not None:
            audio_path = app.state.uploads.get(audio_id)
            if audio_path is None or not audio_path.exists():
                raise HTTPException(status_code=404, detail="Unknown audio_id")
            data = await asyncio.to_thread(audio_path.read_bytes)
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide multipart 'file' or a previously uploaded 'audio_id'",
            )

        def sse(payload: dict[str, Any]) -> str:
            return (
                "data: "
                + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                + "\n\n"
            )

        if stream:
            pcm = await asyncio.to_thread(_decode_audio_bytes, data)
            target = max(1600, int(pool_seconds * SAMPLE_RATE))
            total_seconds = pcm.size / SAMPLE_RATE
            request_id = f"transcription-{uuid4()}"

            async def generate() -> AsyncIterator[str]:
                buffer = np.empty(0, dtype=np.float32)
                results: list[TranscriptionResult] = []
                completed_seconds = 0.0
                try:
                    buffer = np.concatenate((buffer, pcm))
                    while buffer.size >= target:
                        result = await asyncio.to_thread(
                            vx.transcribe_pcm, buffer[:target], decode=decode
                        )
                        results.append(result)
                        completed_seconds += result.audio_seconds
                        if result.text:
                            yield sse(
                                {
                                    "type": "transcript.text.delta",
                                    "delta": result.text,
                                    "completed_seconds": completed_seconds,
                                    "total_seconds": total_seconds,
                                    "progress": (
                                        min(1.0, completed_seconds / total_seconds)
                                        if total_seconds
                                        else 1.0
                                    ),
                                }
                            )
                        buffer = buffer[target:]

                    if buffer.size:
                        result = await asyncio.to_thread(
                            vx.transcribe_pcm,
                            np.pad(buffer, (0, target - buffer.size)),
                            decode=decode,
                        )
                        result.audio_seconds = buffer.size / SAMPLE_RATE
                        results.append(result)
                        completed_seconds += result.audio_seconds
                        if result.text:
                            yield sse(
                                {
                                    "type": "transcript.text.delta",
                                    "delta": result.text,
                                    "completed_seconds": completed_seconds,
                                    "total_seconds": total_seconds,
                                    "progress": (
                                        min(1.0, completed_seconds / total_seconds)
                                        if total_seconds
                                        else 1.0
                                    ),
                                }
                            )

                    final = TranscriptionResult(
                        text=_join_text([r.text for r in results]),
                        ids=[token for r in results for token in r.ids],
                        spans=[span for r in results for span in r.spans],
                        audio_seconds=sum(r.audio_seconds for r in results),
                        elapsed_seconds=sum(r.elapsed_seconds for r in results),
                    )
                    await asyncio.to_thread(_write_result_metadata, audio_path, final)
                    payload: dict[str, Any] = {
                        "type": "transcript.text.done",
                        "text": final.text,
                        "audio_seconds": final.audio_seconds,
                        "elapsed_seconds": final.elapsed_seconds,
                        "rtf": final.rtf,
                    }
                    usage = _duration_usage(final.audio_seconds)
                    if usage is not None:
                        payload["usage"] = usage
                    yield sse(payload)
                    yield "data: [DONE]\n\n"
                except Exception as exc:
                    yield sse(
                        {
                            "type": "error",
                            "error": {"message": str(exc)},
                        }
                    )

            return StreamingResponse(
                generate(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Request-Id": request_id,
                },
            )

        pcm = await asyncio.to_thread(_decode_audio_bytes, data)
        result = await asyncio.to_thread(vx.transcribe_pcm, pcm, decode=decode)
        result.text = result.text.strip()
        await asyncio.to_thread(_write_result_metadata, audio_path, result)
        return _transcription_response(result, response_format, language)

    @app.websocket("/v1/audio/ws")
    async def ws_stream(
        ws: WebSocket, pool_seconds: float = 20.0, input_format: str = "auto"
    ):
        await ws.accept()
        session: _AudioStreamSession | None = None
        results_task: asyncio.Task | None = None
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") and session is not None:
                    await session.write(msg["bytes"])
                elif msg.get("text"):
                    try:
                        obj = json.loads(msg["text"])
                    except Exception:
                        continue
                    if obj.get("type") == "start" and session is None:
                        filename = obj.get("filename")
                        day_dir = upload_dir / time.strftime("%Y%m%d")
                        day_dir.mkdir(parents=True, exist_ok=True)
                        audio_path = day_dir / (
                            f"{time.strftime('%H%M%S')}_{uuid4().hex[:8]}_"
                            f"{_safe_filename(filename)}"
                        )
                        session = _AudioStreamSession(
                            vx,
                            float(obj.get("pool_seconds", pool_seconds)),
                            str(obj.get("format", input_format)),
                            int(obj.get("sample_rate", SAMPLE_RATE)),
                            audio_path=audio_path,
                            decode=("att_rescore" if bool(obj.get("rescore")) else None),
                        )
                        await session.start()

                        async def drain_and_send() -> None:
                            try:
                                async for result, is_final in session.iter_results():
                                    payload = result.as_dict()
                                    payload["type"] = "final" if is_final else "partial"
                                    if is_final:
                                        payload["audio_path"] = str(audio_path)
                                        await asyncio.to_thread(
                                            _write_result_metadata,
                                            audio_path,
                                            result,
                                        )
                                    await ws.send_json(payload)
                            except Exception as exc:
                                await ws.send_json(
                                    {"type": "error", "detail": str(exc)}
                                )

                        results_task = asyncio.create_task(drain_and_send())
                    elif obj.get("type") == "stop":
                        break
        finally:
            if session is not None:
                await session.finish()
                if results_task is not None:
                    try:
                        await results_task
                    except Exception:
                        pass
                if session.proc is not None and session.proc.returncode:
                    try:
                        await ws.send_json(
                            {
                                "type": "error",
                                "detail": f"audio decoder exited with code {session.proc.returncode}",
                            }
                        )
                    except Exception:
                        pass
                await session.close()
            await ws.close()

    @app.get("/", include_in_schema=False, response_class=HTMLResponse)
    async def root() -> HTMLResponse:
        return HTMLResponse(_CLIENT_HTML, headers={"Cache-Control": "no-store"})

    # ── music recognition endpoints ──────────────────────────────────────────────
    # Sessions must survive a server restart (and a reboot), so do not use /tmp
    # by default.  Override with VELOX_MUSIC_OUTPUT_DIR when the data belongs
    # on another volume.
    _default_music_root = (Path(__file__).resolve().parents[2]
                           / "output" / "music_sessions")
    _music_output_dir = Path(os.environ.get(
        "VELOX_MUSIC_OUTPUT_DIR") or _default_music_root)
    try:
        _music_output_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Last-resort demo fallback; the startup warning makes this visible.
        _music_output_dir = Path("/tmp/veloxvoice_music_output")
        _music_output_dir.mkdir(parents=True, exist_ok=True)
    _music_index_path = _music_output_dir / "_index.json"
    _music_index_lock = threading.Lock()
    _lyrics_jobs: set[str] = set()
    _stems_jobs: set[tuple[str, str]] = set()
    _stem_models = ("htdemucs_ft", "htdemucs_6s", "mel_band_roformer", "fusion_4stem")
    _audio_suffixes = (".mp3", ".wav", ".flac", ".ogg", ".m4a")
    _derived_audio_names = {
        "vocals.wav", "instrumental.wav", "no_vocals.wav",
        "piano_A_synth.wav", "piano_B.wav",
        "piano_mix.wav", "piano_vocal.wav", "piano_instrumental.wav",
        "studio_drum_kick.wav", "studio_drum_snare.wav",
        "studio_drum_closed_hat.wav", "studio_drum_open_hat.wav",
        "studio_drum_crash.wav",
    }

    def _original_audio_files(music_dir: Path) -> list[Path]:
        """Uploaded song only — never an exact generated stem/piano render."""
        return [f for f in music_dir.iterdir()
                if f.is_file() and f.suffix.lower() in _audio_suffixes
                and f.name not in _derived_audio_names
                and not f.name.startswith("studio_drum_")]

    def _read_music_index() -> dict:
        if not _music_index_path.exists():
            return {}
        try:
            data = json.loads(_music_index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_music_index(index: dict) -> None:
        tmp = _music_index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(index, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        tmp.replace(_music_index_path)

    def _session_meta(session: str) -> dict:
        path = _music_output_dir / session / "session_meta.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    _STUDIO_MIDI_NAMES = {
        "studio_mix": "studio_mix.mid",
        "studio_piano": "studio_piano.mid",
        "studio_guitar": "studio_guitar.mid",
        "studio_bass": "studio_bass.mid",
        "studio_drums": "studio_drums.mid",
        "studio_vocal": "studio_vocal.mid",
        "studio_electronic": "studio_electronic.mid",
    }
    _STAFF_ABC_NAMES = {
        "a": "piano_A_staff.abc",
        "b": "piano_B_staff.abc",
        "sheet": "sheet_staff.abc",
        "guitar": "guitar_staff.abc",
        "studio": "studio_staff.abc",
        "piano_bytedance": "piano_bytedance_staff.abc",
    }
    _STAFF_MODE_ENGINES = {
        "a": "piano",
        "b": "piano",
        "sheet": "sheetsage",
        "guitar": "guitar",
        "studio": "studio",
        "piano_bytedance": "piano_bytedance",
    }

    def _staff_artifact_stamp(music_dir: Path, mode: str) -> float | None:
        """Return newest mtime of the artifacts for one staff mode."""
        if mode == "a":
            names = ("piano_A_staff.abc", "piano_A_notes.json")
        elif mode == "b":
            names = ("piano_B_staff.abc", "piano_B_notes.json")
        elif mode == "sheet":
            names = ("sheet_staff.abc", "sheet_staff_events.json")
        elif mode == "guitar":
            names = ("guitar_staff.abc", "guitar_events.json")
        elif mode == "studio":
            names = ("studio_staff.abc", "studio_staff_events.json")
        elif mode == "piano_bytedance":
            names = ("piano_bytedance_staff.abc",
                     "piano_bytedance_staff_events.json")
        else:
            return None
        stamps = []
        for name in names:
            path = music_dir / name
            if path.is_file():
                stamps.append(path.stat().st_mtime)
        return max(stamps) if stamps else None

    def _session_staff_mode(music_dir: Path, meta: dict | None = None) -> str:
        """Pick the most recent usable staff mode for an existing session.

        ``session_meta.json`` records the last engine explicitly; old sessions
        without that marker fall back to the newest staff/notes artifact so a
        session switched to Guitar mode stays Guitar on reload.
        """
        meta = meta if meta is not None else _session_meta(music_dir.name)
        last = str(meta.get("last_staff_mode") or "").strip()
        if last in _STAFF_ABC_NAMES:
            if _staff_artifact_stamp(music_dir, last) is not None:
                return last
        stamped = []
        for candidate in ("guitar", "studio", "piano_bytedance",
                          "a", "b", "sheet"):
            stamp = _staff_artifact_stamp(music_dir, candidate)
            if stamp is not None:
                stamped.append((stamp, candidate))
        if stamped:
            return max(stamped)[1]
        if (music_dir / "piano_A_notes.json").exists():
            return "a"
        return "sheet"

    def _write_session_engine(music_dir: Path, engine: str,
                              staff_mode: str, staff_file: str) -> None:
        meta = _session_meta(music_dir.name)
        meta.update({
            "last_engine": engine,
            "last_staff_mode": staff_mode,
            "last_staff_file": staff_file,
        })
        try:
            (music_dir / "session_meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=1),
                encoding="utf-8")
        except OSError:
            pass

    def _load_cached_music_result(music_dir: Path) -> dict | None:
        """Reuse the SheetSage2 export when an existing session is re-run.

        Guitar / studio / piano_bytedance all build on the same cached
        playback.json + result.json.  Re-running the SheetSage2 model for an
        already transcribed session added ~3.8 s on GB10 (the UI showed it as
        a slow engine switch).
        """
        result_path = music_dir / "result.json"
        playback_path = music_dir / "playback.json"
        if not (result_path.is_file() and playback_path.is_file()):
            return None
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            playback = json.loads(playback_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(result, dict) or not isinstance(playback, dict):
            return None
        if not playback.get("tracks") and not result.get("num_events"):
            return None
        if "duration_seconds" not in result and "duration" not in playback:
            return None
        return result

    def _session_list_item(session_dir: Path) -> dict | None:
        session = session_dir.name
        try:
            audio_files = _original_audio_files(session_dir)
        except Exception:
            return None
        meta = _session_meta(session)
        result = {}
        result_path = session_dir / "result.json"
        if result_path.exists():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except Exception:
                result = {}
        playback = {}
        playback_path = session_dir / "playback.json"
        if playback_path.exists():
            try:
                playback = json.loads(playback_path.read_text(encoding="utf-8"))
            except Exception:
                playback = {}
        lyrics = {}
        lyrics_path = session_dir / "lyrics.json"
        if lyrics_path.exists():
            try:
                lyrics = json.loads(lyrics_path.read_text(encoding="utf-8"))
            except Exception:
                lyrics = {}
        timed = bool(lyrics.get("lines"))
        has_piano = (session_dir / "piano_A_notes.json").exists()
        has_stems = ((session_dir / "vocals.wav").is_file() and
                     (session_dir / "instrumental.wav").is_file())
        has_vocal = any(
            str(track.get("name", "")).lower().startswith("vocal") and
            track.get("notes")
            for track in playback.get("tracks", []))
        filename = (meta.get("original_filename") or
                    (audio_files[0].name if audio_files else
                     f"{session}.wav"))
        title = Path(filename).stem or session
        duration = (result.get("duration_seconds") or
                    playback.get("duration") or 0)
        staff_mode = _session_staff_mode(session_dir, meta)
        # Directory mtime is the copy/creation time and can be newer than the
        # artifacts.  Use the newest meaningful file for "updated_at".
        stamp_names = (
            "result.json", "playback.json", "lyrics.json",
            "score.abc", "sheet_staff_events.json",
            "piano_A_staff_events.json", "piano_B_staff_events.json",
            "piano_A_notes.json", "piano_B.wav",
            "guitar_staff.abc", "guitar_events.json", "guitar_tab.json",
            "studio_staff.abc", "studio_staff_events.json",
            "piano_bytedance_staff.abc",
            "piano_bytedance_staff_events.json",
            "vocals.wav", "instrumental.wav",
        )
        stamps = [(session_dir / name).stat().st_mtime
                  for name in stamp_names
                  if (session_dir / name).is_file()]
        if audio_files:
            stamps.append(audio_files[0].stat().st_mtime)
        mtime = max(stamps) if stamps else session_dir.stat().st_mtime
        created = meta.get("created_at")
        if not created:
            created = datetime.fromtimestamp(mtime, timezone.utc).isoformat()
        return {
            "session": session,
            "title": title,
            "filename": filename,
            "duration_seconds": round(float(duration), 2) if duration else None,
            "num_events": result.get("num_events"),
            "engine": _STAFF_MODE_ENGINES.get(staff_mode, "sheetsage"),
            "staff_mode": staff_mode,
            "has_piano": has_piano,
            "has_stems": has_stems,
            "has_vocal": has_vocal,
            "has_timed_lyrics": timed,
            "lyrics_source": lyrics.get("source"),
            "has_lyrics": bool(lyrics.get("lyrics") or timed),
            "created_at": created,
            "updated_at": datetime.fromtimestamp(
                mtime, timezone.utc).isoformat(),
            "client_url": f"/client?tab=music&session={session}",
            "staff_url": f"/piano-staff?session={session}&mode={staff_mode}",
        }

    @app.post("/v1/audio/music/upload")
    async def music_upload(file: UploadFile = File(...)) -> JSONResponse:
        """Upload a song; identical content reuses the existing session."""
        data = await file.read()
        if not data:
            raise HTTPException(400, "Uploaded audio file is empty")
        digest = hashlib.sha256(data).hexdigest()
        safe_name = _safe_filename(file.filename or "song.mp3")
        with _music_index_lock:
            index = _read_music_index()
            existing = index.get(digest)
            existing_session = (existing.get("session")
                                if isinstance(existing, dict) else None)
            existing_dir = (_music_output_dir / existing_session
                            if existing_session else None)
            existing_audio = (_original_audio_files(existing_dir)
                              if existing_dir is not None and
                              existing_dir.is_dir() else [])
            if existing_dir is not None and existing_audio:
                audio_path = existing_audio[0]
                meta = _session_meta(existing_session)
                return JSONResponse({
                    "upload_id": existing_session,
                    "session": existing_session,
                    "reused": True,
                    "filename": meta.get("original_filename") or
                                file.filename,
                    "saved_filename": audio_path.name,
                    "audio_path": str(audio_path),
                    "size": audio_path.stat().st_size
                            if audio_path.exists() else len(data),
                    "sha256": digest,
                    "client_url": f"/client?tab=music&session={existing_session}",
                    "staff_url": f"/piano-staff?session={existing_session}"
                                 f"&mode=sheet",
                })

            upload_id = uuid4().hex[:12]
            music_dir = _music_output_dir / upload_id
            music_dir.mkdir(parents=True, exist_ok=True)
            audio_path = music_dir / safe_name
            audio_path.write_bytes(data)
            created_at = datetime.now(timezone.utc).isoformat()
            meta = {
                "session": upload_id,
                "original_filename": file.filename or safe_name,
                "saved_filename": safe_name,
                "size": len(data),
                "sha256": digest,
                "created_at": created_at,
            }
            (music_dir / "session_meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=1),
                encoding="utf-8")
            index[digest] = {
                "session": upload_id,
                "filename": file.filename or safe_name,
                "saved_filename": safe_name,
                "size": len(data),
                "created_at": created_at,
            }
            _write_music_index(index)
        return JSONResponse({
            "upload_id": upload_id,
            "session": upload_id,
            "reused": False,
            "filename": file.filename,
            "saved_filename": safe_name,
            "audio_path": str(audio_path),
            "size": len(data),
            "sha256": digest,
            "client_url": f"/client?tab=music&session={upload_id}",
            "staff_url": f"/piano-staff?session={upload_id}&mode=sheet",
        })

    @app.post("/v1/audio/music/transcriptions")
    async def music_transcribe(upload_id: str = Form(...),
                               engine: str = Form("sheetsage")):
        """Music audio transcription / studio lanes / piano comparison.

        Supported engines:
        * ``sheetsage`` – SheetSage2 lead sheet + staff.
        * ``piano`` – alias of sheetsage (piano-oriented staff).
        * ``guitar`` – SheetSage melody assigned to acoustic guitar + tab.
        * ``studio`` – full studio_engine: RH piano / guitar / LH piano /
          bass / studio drum lanes from separated stems.
        * ``piano_bytedance`` – ByteDance CRNN piano transcription FIRST,
          then code-validated comparison against SheetSage melody.
        """
        music_dir = _music_output_dir / upload_id
        if not music_dir.exists():
            raise HTTPException(404, f"Upload {upload_id} not found")

        audio_files = _original_audio_files(music_dir)
        if not audio_files:
            raise HTTPException(404, "No audio file in upload")

        audio_path = audio_files[0]
        engine = str(engine or "sheetsage").strip().lower()
        allowed = ("sheetsage", "piano", "guitar", "studio", "piano_bytedance")
        if engine not in allowed:
            raise HTTPException(400, f"engine must be one of {', '.join(allowed)}")

        from veloxvoice.audio.music import studio_engine

        # The simple SheetSage/guitar music routes keep the mainline loader
        # path.  Only the demo Studio/Piano-ByteDance cascades need the lazy
        # single-decode source shared across their downstream models.
        audio_source = (studio_engine.AudioSource(audio_path)
                        if engine in ("studio", "piano_bytedance") else None)
        from veloxvoice.audio.music.piano_engine import (
            build_sheet_staff, run_bundle, session_duration, transcribe_a)

        studio_result = None
        guitar_result = None
        pbd_result = None
        bytedance_notes = None

        _t0 = time.monotonic()
        cached_result = _load_cached_music_result(music_dir)
        if engine == "piano_bytedance":
            # Requirement: ByteDance piano CRNN runs FIRST; comparison against
            # SheetSage + code evidence happens afterwards.
            try:
                piano_pcm = await asyncio.to_thread(audio_source.mono, 16000)
                bytedance_notes = await asyncio.to_thread(
                    transcribe_a, str(audio_path), audio=piano_pcm,
                    sample_rate=16000)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(
                    500, f"ByteDance piano transcription failed: {type(exc).__name__}: {exc}")
            print(f"[music-timing] piano_bytedance CRNN: "
                  f"{(time.monotonic() - _t0) * 1000:.0f}ms")
        if cached_result is not None:
            result = cached_result
            print(f"[music-timing] model: cached "
                  f"({(time.monotonic() - _t0) * 1000:.0f}ms)")
        else:
            result = await _do_music_transcribe(
                str(audio_path), music_dir, audio_source=audio_source)
        _t1 = time.monotonic()
        print(f"[music-timing] model: {(_t1-_t0)*1000:.0f}ms")

        _base = "/v1/audio/music/score/" + music_dir.name
        elapsed = result.get("elapsed_seconds", 0)
        duration_s = (result.get("duration_seconds") or
                      await asyncio.to_thread(session_duration, music_dir))
        abc_text = None
        metrics = None
        staff_mode = "sheet"
        view = "scroll_staff"
        staff_file = "sheet_staff.abc"
        num_events = result.get("num_events", 0)
        staff_started = time.monotonic()

        if engine == "piano_bytedance":
            _ta = time.monotonic()
            pbd_result = await asyncio.to_thread(
                studio_engine.finish_piano_bytedance,
                music_dir, bytedance_notes, audio_path=str(audio_path),
                audio_source=audio_source)
            _tb = time.monotonic()
            print(f"[music-timing] piano_bytedance validate: {(_tb-_ta)*1000:.0f}ms")
            staff_mode = "piano_bytedance"
            view = "piano_staff"
            staff_file = "piano_bytedance_staff.abc"
            abc_text = pbd_result.get("abc")
            metrics = {"validated": {"notes": len(pbd_result.get("notes") or [])},
                       "comparison": pbd_result.get("comparison") or {}}
            num_events = len(pbd_result.get("notes") or [])
        elif engine == "guitar":
            _ta = time.monotonic()
            guitar_result = await asyncio.to_thread(
                studio_engine.build_guitar_bundle,
                music_dir, str(audio_path), run_stems=False,
                audio_source=audio_source)
            _tb = time.monotonic()
            print(f"[music-timing] guitar engine: {(_tb-_ta)*1000:.0f}ms")
            staff_mode = "guitar"
            view = "scroll_staff"
            staff_file = "guitar_staff.abc"
            abc_text = guitar_result.get("abc")
            num_events = len((guitar_result.get("tracks") or {}).get("lanes", {}).get("guitar") or [])
        elif engine == "studio":
            _ta = time.monotonic()
            studio_result = await asyncio.to_thread(
                studio_engine.build_studio_bundle,
                music_dir, str(audio_path), run_stems=True,
                audio_source=audio_source)
            _tb = time.monotonic()
            print(f"[music-timing] studio engine: {(_tb-_ta)*1000:.0f}ms")
            staff_mode = "studio"
            view = "studio_staff"
            staff_file = "studio_staff.abc"
            abc_text = studio_result.get("abc")
            lanes = (studio_result.get("tracks") or {}).get("lanes") or {}
            num_events = sum(len(lanes.get(lane) or []) for lane in
                             ("vocal", "piano_r", "piano_l", "guitar",
                              "electronic", "bass"))
            num_events += len((studio_result.get("drums") or {}).get("events") or [])
        else:
            # sheetsage / piano (alias): keep the original three-track staff.
            await asyncio.to_thread(build_sheet_staff, music_dir)
            staff_file = "sheet_staff.abc"

        abc_file = music_dir / staff_file
        if abc_text is None and abc_file.exists():
            abc_text = abc_file.read_text(encoding="utf-8", errors="replace")
        staff_elapsed = time.monotonic() - staff_started

        svg_pages = []
        for f in sorted(music_dir.glob("score_*.svg")):
            svg_pages.append({
                "page": int(f.stem.split("_")[1]),
                "url": f"/v1/audio/music/score/{music_dir.name}/{f.name}",
            })

        _t2 = time.monotonic()
        print(f"[music-timing] response build: {(_t2-_t1)*1000:.0f}ms")
        print(f"[music-timing] staff build: {staff_elapsed*1000:.0f}ms")

        payload = {
            "view": view,
            "engine": engine,
            "staff_mode": staff_mode,
            "staff_url": (f"/piano-staff?session={music_dir.name}"
                          f"&mode={staff_mode}"),
            "client_url": f"/client?tab=music&session={music_dir.name}",
            "abc": abc_text,
            "abc_measures": result.get("abc_measures", 0),
            "abc_error": result.get("abc_error"),
            "svg_pages": svg_pages,
            "pages_pending": not svg_pages,
            "pages_list_url": _base + "/pages",
            "num_events": num_events,
            "duration_seconds": duration_s,
            "output_dir": str(music_dir),
            "session": music_dir.name,
            "audio_url": _base + "/" + audio_path.name,
            "playback_url": _base + "/playback.json" if (music_dir / "playback.json").exists() else None,
            "pages_url": _base + "/score_pages.json" if (music_dir / "score_pages.json").exists() else None,
            "midi_files": {
                "full": _base + "/transcription.mid",
                "vocal": _base + "/melody_vocal.mid",
                "instrumental": _base + "/melody_instrumental.mid",
                "chords": _base + "/chords.mid",
                **{
                    key: _base + "/" + name
                    for key, name in _STUDIO_MIDI_NAMES.items()
                    if (music_dir / name).is_file()
                },
            },
            "piano_wav": _base + "/piano/mix",
            "piano_wavs": {
                part: _base + "/piano/" + part for part in ("mix", "vocal", "instrumental")
            },
            "processing": {
                "elapsed_seconds": round(elapsed, 3),
                "audio_duration_seconds": round(duration_s, 3),
                "rtf": round(elapsed / duration_s, 5) if duration_s > 0 else None,
                "wall_time_seconds": round(time.monotonic() - _t0, 3),
                "staff_elapsed_seconds": round(staff_elapsed, 3),
                "num_tokens": len(result.get("tokens", [])[0]) if result.get("tokens") else 0,
                "num_windows": len(result.get("tokens", [])),
                "cached_transcription": cached_result is not None,
            },
        }
        if metrics is not None:
            payload["metrics"] = metrics
        if pbd_result is not None:
            payload["comparison"] = pbd_result.get("comparison") or {}
            payload["comparison_url"] = _base + "/piano_bytedance_comparison.json"
            payload["validated_notes_url"] = _base + "/piano_bytedance_notes.json"
            payload["bytedance_first"] = True
        if guitar_result is not None:
            tab = guitar_result.get("tab") or {}
            payload["guitar_tab_url"] = _base + "/guitar_tab.json"
            payload["studio"] = {
                "engine": "guitar",
                "tracks_url": _base + "/guitar_tab.json",
                "staff_url": _base + "/guitar_staff.abc",
                "counts": {"guitar": len(tab.get("notes") or [])},
                "sources": tab.get("sources") or {},
            }
        if studio_result is not None:
            drums = studio_result.get("drums") or {}
            stem_urls = {}
            for lane, info in (drums.get("stems") or {}).items():
                name = info.get("name") if isinstance(info, dict) else None
                if name:
                    stem_urls[lane] = _base + "/" + name
            studio_tracks = studio_result.get("tracks") or {}
            lanes = studio_tracks.get("lanes") or {}
            counts = {lane: len(lanes.get(lane) or []) for lane in
                      ("vocal", "piano_r", "piano_l", "guitar",
                       "electronic", "bass")}
            counts["drums"] = len(drums.get("events") or [])
            counts["chords"] = len(studio_tracks.get("chords") or studio_result.get("chords") or [])
            payload["studio"] = {
                "engine": "studio",
                "tracks_url": _base + "/studio_tracks.json",
                "staff_url": _base + "/studio_staff.abc",
                "drums_url": _base + "/studio_drums.json",
                "drum_stems": stem_urls,
                "drum_kit": drums.get("kit") or studio_result.get("meta", {}).get("drums", {}).get("kit"),
                "sources": studio_result.get("sources") or {},
                "classification": {k: v for k, v in (studio_result.get("classification") or {}).items()
                                   if k != "details"},
                "stems": studio_result.get("stems") or {},
                "bpm": studio_tracks.get("bpm"),
                "meter": studio_tracks.get("meter"),
                "key": studio_tracks.get("key"),
                "bars": studio_tracks.get("bars"),
                "duration": studio_tracks.get("duration"),
                "context": studio_tracks.get("context"),
                "counts": counts,
            }
            payload["drum_kit"] = payload["studio"]["drum_kit"]
            payload["drum_stems"] = stem_urls
        _write_session_engine(music_dir, engine, staff_mode, staff_file)
        return JSONResponse(payload)

    def _ensure_playback_bundle(music_dir: Path) -> None:
        """Rebuild the playback MIDI bundle from melody.mid + chord.lab when absent"""
        if (music_dir / "transcription.mid").exists():
            return
        if not (music_dir / "melody.mid").exists():
            raise HTTPException(404, "No transcription for this session")
        duration = None
        result_path = music_dir / "result.json"
        if result_path.exists():
            try:
                duration = json.loads(result_path.read_text(
                    encoding="utf-8")).get("duration_seconds")
            except Exception:
                duration = None
        from veloxvoice.audio.music.music_midi import export_playback

        export_playback(music_dir, None, duration)

    @app.get("/v1/audio/music/session/{session}")
    async def music_session_info(session: str):
        """Return the artifacts of an existing transcription session.

        Used by the demo page to reopen a session without re-uploading.
        """
        music_dir = _music_output_dir / session
        if not music_dir.exists():
            raise HTTPException(404, f"Session {session} not found")
        if (music_dir / "studio_tracks.json").is_file():
            from veloxvoice.audio.music import studio_midi
            try:
                await asyncio.to_thread(studio_midi.ensure_studio_midis, music_dir)
            except Exception:
                pass
        audio_files = _original_audio_files(music_dir)
        if not audio_files:
            raise HTTPException(404, "No audio file in session")
        audio = audio_files[0]
        base = f"/v1/audio/music/score/{session}"
        result = {}
        result_path = music_dir / "result.json"
        if result_path.exists():
            try:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            except Exception:
                result = {}
        midi = {}
        for part, name in (("full", "transcription.mid"),
                           ("vocal", "melody_vocal.mid"),
                           ("instrumental", "melody_instrumental.mid"),
                           ("chords", "chords.mid")):
            if (music_dir / name).exists():
                midi[part] = f"{base}/{name}"
        for key, name in _STUDIO_MIDI_NAMES.items():
            if (music_dir / name).exists():
                midi[key] = f"{base}/{name}"
        piano = {}
        for part in ("mix", "vocal", "instrumental"):
            if (music_dir / f"piano_{part}.wav").exists():
                piano[part] = f"/v1/audio/music/score/{session}/piano/{part}"
        meta = _session_meta(session)
        staff_mode = _session_staff_mode(music_dir, meta)
        staff_abc = _STAFF_ABC_NAMES.get(staff_mode, "sheet_staff.abc")
        abc_name = (staff_abc if (music_dir / staff_abc).exists()
                    else "score.abc")
        lyrics = {}
        lyrics_path = music_dir / "lyrics.json"
        if lyrics_path.exists():
            try:
                lyrics = json.loads(lyrics_path.read_text(encoding="utf-8"))
            except Exception:
                lyrics = {}
        stems = {}
        for stem_model in _stem_models:
            stem_payload = _read_stem_status(music_dir, stem_model)
            if stem_payload:
                stems[stem_model] = stem_payload
        return JSONResponse({
            "session": session,
            "title": Path(meta.get("original_filename") or audio.name).stem,
            "created_at": meta.get("created_at"),
            "audio_url": f"{base}/{audio.name}",
            "abc_url": f"{base}/{abc_name}",
            "lead_sheet_abc_url": f"{base}/score.abc",
            "pages_url": f"{base}/pages",
            "playback_url": f"{base}/playback.json",
            "staff_mode": staff_mode,
            "staff_url": f"/piano-staff?session={session}&mode={staff_mode}",
            "client_url": f"/client?tab=music&session={session}",
            "has_stems": ((music_dir / "vocals.wav").is_file() and
                          (music_dir / "instrumental.wav").is_file()),
            "stems": stems,
            "has_timed_lyrics": bool(lyrics.get("lines")),
            "lyrics_source": lyrics.get("source"),
            "midi_files": midi,
            "piano_wavs": piano,
            "guitar_tab_url": (f"{base}/guitar_tab.json"
                               if (music_dir / "guitar_tab.json").exists()
                               else None),
            "num_events": result.get("num_events"),
            "duration_seconds": result.get("duration_seconds"),
        })

    @app.get("/v1/audio/music/sessions")
    async def music_sessions(limit: int = 50):
        """List persisted music sessions, newest first."""
        def _list() -> list[dict]:
            items = []
            for entry in _music_output_dir.iterdir():
                if not entry.is_dir():
                    continue
                if not re.fullmatch(r"[0-9a-f]{12}", entry.name):
                    continue
                item = _session_list_item(entry)
                if item is not None:
                    items.append(item)
            items.sort(key=lambda item: item.get("updated_at") or "",
                       reverse=True)
            return items[:max(1, min(int(limit or 50), 200))]

        return JSONResponse({
            "root": str(_music_output_dir),
            "sessions": await asyncio.to_thread(_list),
        })

    @app.get("/v1/audio/music/score/{session}/pages")
    async def music_score_pages(session: str):
        """Render all score pages on first call; return the page list JSON.

        Laziness keeps transcribe fast: the (multi-second) playwright render
        happens in the background while the client already shows ABC/MIDI.
        """
        music_dir = _music_output_dir / session
        if not music_dir.exists():
            raise HTTPException(404, f"Session {session} not found")

        def _render():
            from veloxvoice.audio.music.music_rendering import render_outputs

            render_assets = Path(__file__).resolve().parents[2] / "render_assets"
            render_outputs(input_dir=music_dir, output_dir=music_dir,
                           score="svg", audio=False,
                           assets_dir=str(render_assets) if render_assets.exists() else None)
        
        if not list(music_dir.glob("score_*.svg")):
            await asyncio.to_thread(_render)

        pages = []
        for f in sorted(music_dir.glob("score_*.svg")):
            pages.append({
                "page": int(f.stem.split("_")[1]),
                "url": f"/v1/audio/music/score/{session}/{f.name}",
            })
        return JSONResponse({"svg_pages": pages})

    @app.get("/v1/audio/music/score/{session}/piano/{part}")
    async def music_score_piano(session: str, part: str):
        """Piano-render one part on demand."""
        if part not in ("mix", "vocal", "instrumental"):
            raise HTTPException(404, "Unknown part")
        
        music_dir = _music_output_dir / session

        target = music_dir / f"piano_{part}.wav"
        if not target.exists():
            try:
                await asyncio.to_thread(_ensure_playback_bundle, music_dir)
            except HTTPException:
                raise
            midi = music_dir / "transcription.mid"
            if not midi.exists():
                raise HTTPException(404, "No transcription for this session")
            
            def _render():
                from veloxvoice.audio.music.music_rendering import render_outputs

                render_assets = Path(__file__).resolve().parents[2] / "render_assets"
                render_outputs(input_dir=music_dir, output_dir=music_dir,
                               audio=True, parts=(part,),
                               assets_dir=str(render_assets) if render_assets.exists() else None)
            
            await asyncio.to_thread(_render)
        
        if not target.exists():
            raise HTTPException(404, f"No {part} notes in this transcription")
        return FileResponse(target, media_type="audio/wav")

    def _stem_names(model: str) -> tuple[str, ...]:
        if model == "htdemucs_6s":
            return ("drums", "bass", "other", "vocals", "guitar",
                    "piano", "instrumental")
        if model == "fusion_4stem":
            return ("drums", "bass", "other", "vocals")
        return ("vocals", "instrumental")

    def _stem_status_path(music_dir: Path, model: str) -> Path:
        return music_dir / "stems" / f"{model}.json"

    def _read_stem_status(music_dir: Path, model: str) -> dict:
        path = _stem_status_path(music_dir, model)
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _stems_complete(music_dir: Path, model: str, payload: dict) -> bool:
        if payload.get("status") != "done":
            return False
        stem_dir = music_dir / "stems" / model
        return all((stem_dir / f"{name}.wav").is_file()
                   for name in _stem_names(model))

    def _stems_job(session: str, audio_path: Path, model: str,
                   force: bool) -> None:
        music_dir = _music_output_dir / session
        status_path = _stem_status_path(music_dir, model)
        status_path.parent.mkdir(parents=True, exist_ok=True)
        base = f"/v1/audio/music/score/{session}/stems/{model}"

        def write(payload: dict) -> None:
            status_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=1),
                encoding="utf-8")

        t0 = time.monotonic()
        try:
            write({"status": "separating", "session": session,
                   "model": model,
                   "sources": list(_stem_names(model))})
            separate_stems = _load_stems_fn()
            result = separate_stems(audio_path, music_dir, device=device,
                                    model=model, force=force)
            duration = None
            try:
                result_file = music_dir / "result.json"
                duration = float(json.loads(
                    result_file.read_text(encoding="utf-8")
                ).get("duration_seconds") or 0) or None
            except Exception:
                duration = None
            payload = {
                "status": "done",
                "session": session,
                "model": model,
                "duration": round(duration, 3) if duration else None,
                "sample_rate": result.get("sample_rate"),
                "separation_seconds": result.get("separation_seconds"),
                "cache_hit": bool(result.get("cache_hit")),
                "sources": list(_stem_names(model)),
                "stems": {
                    name: f"{base}/{Path(path).name}"
                    for name, path in result["stems"].items()
                },
            }
            write(payload)
        except ModuleNotFoundError as exc:
            write({
                "status": "unavailable",
                "session": session,
                "model": model,
                "error": f"Stem separation is unavailable: {exc.name}",
                "missing": exc.name,
            })
        except Exception as exc:  # noqa: BLE001 — surfaced to the client
            if getattr(exc, "unavailable", False):
                write({
                    "status": "unavailable",
                    "session": session,
                    "model": model,
                    "error": str(exc),
                    "missing": getattr(exc, "missing", None),
                })
            else:
                write({
                    "status": "error",
                    "session": session,
                    "model": model,
                    "error": f"{type(exc).__name__}: {exc}",
                    "total_seconds": round(time.monotonic() - t0, 1),
                })
        finally:
            _stems_jobs.discard((session, model))

    @app.post("/v1/audio/music/stems")
    async def music_stems_start(session: str = Form(...),
                                model: str = Form("htdemucs_6s"),
                                force: bool = Form(False)):
        """Start (or reuse) an async Demucs/RoFormer stem job.

        Models:
        * ``htdemucs_ft``: vocals + instrumental (fast baseline)
        * ``htdemucs_6s``: drums, bass, other, vocals, guitar, piano,
          plus a summed instrumental
        * ``mel_band_roformer``: vocals + instrumental (best singing-vocal
          quality; MIT Mel-Band RoFormer checkpoint)
        * ``fusion_4stem``: Mel-Band RoFormer vocals + htdemucs on the
          instrumental (drums/bass/other/vocals; best 4-stem quality)
        """
        if model not in _stem_models:
            raise HTTPException(
                400, f"model must be one of {', '.join(_stem_models)}")
        music_dir = _music_output_dir / session
        audio_files = (_original_audio_files(music_dir)
                       if music_dir.exists() else [])
        if not audio_files:
            raise HTTPException(404, f"Session {session} not found")

        if not force:
            payload = _read_stem_status(music_dir, model)
            if _stems_complete(music_dir, model, payload):
                payload = dict(payload)
                payload["cache_hit"] = True
                return JSONResponse(payload)

        key = (session, model)
        if key in _stems_jobs:
            return JSONResponse({
                "status": "running", "session": session, "model": model,
            })
        _stems_jobs.add(key)
        threading.Thread(target=_stems_job,
                         args=(session, audio_files[0], model, force),
                         daemon=True).start()
        return JSONResponse({
            "status": "started", "session": session, "model": model,
        })

    @app.get("/v1/audio/music/stems/{session}")
    async def music_stems_get(session: str,
                              model: str = "htdemucs_6s"):
        if model not in _stem_models:
            raise HTTPException(
                400, f"model must be one of {', '.join(_stem_models)}")
        music_dir = _music_output_dir / session
        if not music_dir.exists():
            raise HTTPException(404, f"Session {session} not found")
        payload = _read_stem_status(music_dir, model)
        if not payload:
            return JSONResponse({
                "status": "idle", "session": session, "model": model,
            })
        if payload.get("status") == "done" and not _stems_complete(
                music_dir, model, payload):
            payload = dict(payload)
            payload["status"] = "stale"
            payload["error"] = "stem files are missing; restart the job"
        return JSONResponse(payload)

    @app.post("/v1/audio/music/lyrics")
    async def music_lyrics_start(session: str = Form(...)):
        """Start the background lyrics recognition:
        
        demucs separation + ASR on the vocal stem.
        """
        music_dir = _music_output_dir / session
        audio_files = (_original_audio_files(music_dir)
                       if music_dir.exists() else [])
        if not audio_files:
            raise HTTPException(404, f"Session {session} not found")
        # Precomputed timed lyrics are ready immediately, but still run
        # separation if the vocal/instrumental stems do not exist yet.
        lyrics_path = music_dir / "lyrics.json"
        has_stems = ((music_dir / "vocals.wav").is_file() and
                     (music_dir / "instrumental.wav").is_file())
        if lyrics_path.exists():
            try:
                data = json.loads(lyrics_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
            if (data.get("lines") or data.get("status") == "done") and has_stems:
                return JSONResponse({
                    "status": "ready",
                    "source": data.get("source", "precomputed"),
                })
        if session in _lyrics_jobs:
            return JSONResponse({"status": "running"})
        _lyrics_jobs.add(session)
        threading.Thread(target=_lyrics_job, args=(session, audio_files[0]),
                         daemon=True).start()
        return JSONResponse({"status": "started"})

    @app.get("/v1/audio/music/lyrics/{session}")
    async def music_lyrics_get(session: str):
        path = _music_output_dir / session / "lyrics.json"
        if not path.exists():
            return JSONResponse({"status": "idle"})
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    @app.post("/v1/audio/music/lyrics/{session}/lrc")
    async def music_lyrics_lrc(session: str, file: UploadFile = File(...)):
        """Attach a user-supplied LRC timeline to an existing session."""
        music_dir = _music_output_dir / session
        if not music_dir.exists():
            raise HTTPException(404, f"Session {session} not found")
        text = (await file.read()).decode("utf-8", errors="replace")
        lines = []
        for raw in text.splitlines():
            match = re.match(r"\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)$", raw.strip())
            if not match:
                continue
            start = int(match.group(1)) * 60 + float(match.group(2))
            content = match.group(3).strip()
            if content:
                lines.append({"start": round(start, 3), "text": content})
        if not lines:
            raise HTTPException(400, "No [mm:ss.xx] timestamps found in LRC")
        duration = None
        result_path = music_dir / "result.json"
        if result_path.exists():
            try:
                duration = float(json.loads(
                    result_path.read_text(encoding="utf-8")).get("duration_seconds") or 0)
            except Exception:
                duration = None
        if not duration:
            duration = max(line["start"] for line in lines) + 10.0
        for index, line in enumerate(lines):
            end = lines[index + 1]["start"] if index + 1 < len(lines) else duration
            line["end"] = round(min(end, duration), 3)
        payload = {
            "status": "done",
            "source": "lrc",
            "lines": lines,
            "lyrics": "\n".join(line["text"] for line in lines),
        }
        # Keep the separated stems visible after attaching a user LRC.
        lyrics_path = music_dir / "lyrics.json"
        if lyrics_path.exists():
            try:
                previous = json.loads(lyrics_path.read_text(encoding="utf-8"))
            except Exception:
                previous = {}
            for key in ("vocals_url", "instrumental_url", "model",
                        "separation_seconds"):
                if previous.get(key) is not None:
                    payload[key] = previous[key]
        lyrics_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        return JSONResponse(payload)

    def _lyrics_job(session: str, audio_path: Path) -> None:
        out = _music_output_dir / session / "lyrics.json"

        def write(payload: dict) -> None:
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                           encoding="utf-8")

        session_dir = _music_output_dir / session
        base = f"/v1/audio/music/score/{session}"
        previous = {}
        if out.exists():
            try:
                previous = json.loads(out.read_text(encoding="utf-8"))
            except Exception:
                previous = {}
        preserved = {}
        if previous.get("lines"):
            preserved["lines"] = previous["lines"]
            preserved["source"] = previous.get("source", "precomputed")
        preserved_lyrics = previous.get("lyrics") or ""
        t0 = time.monotonic()
        try:
            write({"status": "separating", **preserved})
            separate = _load_separate_fn()
            vocals, instrumental = separate(audio_path, session_dir,
                                            device=device)
            separation_s = time.monotonic() - t0
            model_file = session_dir / "vocals.model"
            model = (model_file.read_text(encoding="utf-8").strip()
                     if model_file.exists() else "demucs")
            stems = {
                "model": model,
                "vocals_url": f"{base}/{vocals.name}",
                "instrumental_url": f"{base}/{instrumental.name}",
                "separation_seconds": round(separation_s, 1),
                **preserved,
            }
            write({"status": "transcribing", **stems})
            if vx is None:
                # Music-only deployments intentionally do not load the ASR
                # checkpoint.  The vocal stem is still the useful result.
                write({
                    "status": "done", "lyrics": preserved_lyrics,
                    "stems_only": True,
                    "note": "ASR model is not loaded; vocal stem ready. "
                            "Upload an LRC file for timed lyrics.",
                    **stems,
                    "total_seconds": round(time.monotonic() - t0, 1),
                })
                return
            t1 = time.monotonic()
            try:
                text = _asr_vocals(vocals)
            except Exception as exc:  # keep the separated stems
                write({
                    "status": "done", "lyrics": preserved_lyrics,
                    "stems_only": True,
                    "asr_error": f"{type(exc).__name__}: {exc}",
                    **stems,
                    "total_seconds": round(time.monotonic() - t0, 1),
                })
                return
            asr_s = time.monotonic() - t1
            write({"status": "done",
                   "lyrics": preserved_lyrics or text, **stems,
                   "asr_seconds": round(asr_s, 1),
                   "total_seconds": round(time.monotonic() - t0, 1)})
        except ModuleNotFoundError as exc:  # optional demucs/ASR dependencies
            write({"status": "unavailable",
                   "error": f"Lyrics alignment is unavailable: {exc.name}. "
                            "Upload an LRC file to enable timed lyrics.",
                   "missing": exc.name})
        except Exception as exc:  # noqa: BLE001 — surfaced to the client
            write({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            _lyrics_jobs.discard(session)

    def _load_separate_module():
        import importlib.util

        tool = Path(__file__).resolve().parents[2] / "tools" / "music" / "separate_vocals.py"
        spec = importlib.util.spec_from_file_location("velox_separate_vocals", tool)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _load_separate_fn():
        return _load_separate_module().separate

    def _load_stems_fn():
        return _load_separate_module().separate_stems

    def _asr_vocals(vocals_path: Path) -> str:
        """Transcribe the vocal stem with the ASR (16 kHz mono PCM)."""
        import soundfile as sf

        from veloxvoice.api import _resample_pcm16k

        pcm, sr = sf.read(str(vocals_path), dtype="float32", always_2d=True)
        pcm = np.asarray(pcm.mean(axis=1), dtype=np.float32).reshape(-1)
        if sr != 16000:
            pcm = _resample_pcm16k(pcm, sr)
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if pcm.size > 16000 * 60 * 12:
            pcm = pcm[:16000 * 60 * 12]  # cap at 12 minutes for the demo
        return vx.transcribe_pcm(pcm).text

    @app.get("/v1/audio/music/score/{session}/render/{page_num}")
    async def music_score_render(session: str, page_num: int):
        """Render ONE page of sheet music as SVG (on-demand, lazy)."""
        music_dir = _music_output_dir / session
        svg_file = music_dir / f"score_{page_num:03d}.svg"
        if svg_file.exists():
            return FileResponse(svg_file, media_type="image/svg+xml")

        # render this page (playwright)
        render_assets = Path(__file__).resolve().parents[4] / "render_assets"
        if not render_assets.exists():
            render_assets = Path(__file__).parent / "render_assets"

        def _render():
            from veloxvoice.audio.music.music_rendering import render_outputs
            render_outputs(
                input_dir=music_dir, output_dir=music_dir,
                score="svg", audio=False,
                assets_dir=str(render_assets))

        await asyncio.to_thread(_render)

        if svg_file.exists():
            return FileResponse(svg_file, media_type="image/svg+xml")
        raise HTTPException(404, f"Page {page_num} render failed")

    @app.get("/v1/audio/music/score/{session}/stems/{model}/{filename}")
    async def music_stem_file(session: str, model: str, filename: str):
        """Serve one separated stem from a session."""
        if model not in _stem_models:
            raise HTTPException(404, "unknown stem model")
        name = Path(filename).name
        root = (_music_output_dir / session / "stems" / model).resolve()
        path = (root / name).resolve()
        if root not in path.parents or path == root or not path.is_file():
            raise HTTPException(404, "Stem file not found")
        media = {
            ".wav": "audio/wav", ".mp3": "audio/mpeg",
            ".flac": "audio/flac", ".ogg": "audio/ogg",
            ".json": "application/json",
        }
        return FileResponse(
            path, media_type=media.get(path.suffix.lower(),
                                       "application/octet-stream"))

    @app.get("/v1/audio/music/score/{session}/{filename}")
    async def music_score_file(session: str, filename: str):
        """Serve SVG/PNG/MIDI/WAV files from the music output directory."""
        # Keep the original basename (spaces/unicode included); only strip
        # directory components. Path containment prevents traversal.
        name = Path(filename).name
        root = (_music_output_dir / session).resolve()
        path = (root / name).resolve()
        if root not in path.parents or path == root:
            raise HTTPException(404, "File not found")
        if not path.is_file() and name in ("transcription.mid", "chords.mid",
                                           "playback.json"):
            await asyncio.to_thread(_ensure_playback_bundle, root)
        if not path.is_file():
            raise HTTPException(404, "File not found")
        media = {
            ".svg": "image/svg+xml", ".png": "image/png",
            ".mid": "audio/midi", ".wav": "audio/wav",
            ".abc": "text/plain", ".json": "application/json",
            ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
            ".flac": "audio/flac", ".ogg": "audio/ogg",
        }
        ext = path.suffix.lower()
        return FileResponse(path, media_type=media.get(ext, "application/octet-stream"))

    @app.get("/piano-staff", include_in_schema=False, response_class=HTMLResponse)
    async def piano_staff() -> HTMLResponse:
        page = Path(__file__).parent / "templates" / "piano_staff.html"
        return HTMLResponse(page.read_text(encoding="utf-8"),
                            headers={"Cache-Control": "no-store"})

    def _staff_payload(session: str, mode: str,
                       guitar_view: str = "tab") -> dict:
        from veloxvoice.audio.music.piano_engine import (
            build_sheet_staff, rebuild_piano_staff, session_duration)

        music_dir = _music_output_dir / session
        if not music_dir.exists():
            raise HTTPException(404, f"Session {session} not found")
        if mode not in ("a", "b", "sheet", "studio", "guitar", "piano_bytedance"):
            raise HTTPException(404, "mode must be a, b, sheet, studio, guitar or piano_bytedance")

        duration = session_duration(music_dir)
        metrics = {}
        audio_url = None
        abc_text = None
        tab_payload = None
        drums_payload = None
        studio_lanes = None
        studio_stems = None
        studio_chords = None
        if mode in ("studio", "guitar", "piano_bytedance"):
            meta_name = {
                "guitar": "guitar_events.json",
                "studio": "studio_staff_events.json",
                "piano_bytedance": "piano_bytedance_staff_events.json",
            }.get(mode, f"{mode}_staff_events.json")
            meta_path = music_dir / meta_name
            meta = {}
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            abc_path = music_dir / f"{mode}_staff.abc"
            originals = _original_audio_files(music_dir)
            if originals:
                audio_url = f"/v1/audio/music/score/{session}/{originals[0].name}"
            if mode == "guitar":
                tab_path = music_dir / "guitar_tab.json"
                if tab_path.exists():
                    try:
                        tab_payload = json.loads(
                            tab_path.read_text(encoding="utf-8"))
                    except Exception:
                        tab_payload = None
            elif mode == "studio":
                drums_path = music_dir / "studio_drums.json"
                if drums_path.exists():
                    try:
                        drums_payload = json.loads(
                            drums_path.read_text(encoding="utf-8"))
                    except Exception:
                        drums_payload = None
                if drums_payload is not None:
                    # Do not expose host absolute paths in the staff payload.
                    raw_stems = drums_payload.get("stems")
                    if isinstance(raw_stems, dict):
                        drums_payload["stems"] = {
                            lane: ({"name": info.get("name"),
                                    "peak": info.get("peak")}
                                   if isinstance(info, dict) else info)
                            for lane, info in raw_stems.items()
                        }
                tracks_path = music_dir / "studio_tracks.json"
                tracks = {}
                if tracks_path.exists():
                    try:
                        tracks = json.loads(
                            tracks_path.read_text(encoding="utf-8"))
                    except Exception:
                        tracks = {}
                studio_lanes = tracks.get("lanes") or {}
                # Isolated stem URLs for Studio solo playback.
                studio_stems = {}
                for stem_name, alias in (
                    ("vocals", "vocals"), ("guitar", "guitar"),
                    ("bass", "bass"), ("piano", "piano"),
                    ("drums", "drums"), ("other", "electronic"),
                ):
                    stem_path = (music_dir / "stems" / "htdemucs_6s"
                                 / f"{stem_name}.wav")
                    if stem_path.is_file():
                        studio_stems[alias] = (
                            f"/v1/audio/music/score/{session}/stems/"
                            f"htdemucs_6s/{stem_name}.wav")
                from veloxvoice.audio.music import studio_engine
                from veloxvoice.audio.music import piano_engine as pe
                context = {}
                if tracks:
                    try:
                        context = tracks.get("context") or pe.score_context(music_dir)
                    except Exception:
                        context = {}
                studio_duration = float(
                    tracks.get("duration") or meta.get("duration") or duration)
                bpm = float(
                    context.get("tempo") or tracks.get("bpm") or
                    meta.get("tempo") or 120)
                meter = str(
                    context.get("meter") or tracks.get("meter") or
                    meta.get("meter") or "4/4")
                try:
                    meter_num, meter_den = [float(x) for x in meter.split("/")[:2]]
                except Exception:
                    meter_num, meter_den = 4.0, 4.0
                bar_seconds = float(context.get("bar_seconds") or (
                    60.0 / max(1.0, bpm) * meter_num * 4.0 /
                    max(1.0, meter_den)))
                # Older bundles mixed generated chord arpeggios into the
                # guitar lane and kept every detected repeat/harmonic; clean on
                # read so stored sessions get the same sparse sustained TAB as
                # newly generated ones.
                studio_lanes = dict(studio_lanes)
                studio_lanes["guitar"] = studio_engine.clean_guitar_lane(
                    studio_lanes.get("guitar") or [],
                    stems_available=bool(studio_stems),
                    bar_seconds=bar_seconds,
                    repeat_tol=0.06,
                    octave_tol=0.04,
                    cluster_tol=0.0,
                    max_notes_per_bar=7,
                    min_onset_gap=0.10,
                    max_notes_per_onset=2,
                )
                studio_chords = tracks.get("chords") or []
                if not studio_chords:
                    try:
                        studio_chords = studio_engine.load_chord_segments(
                            music_dir, tempo=bpm, meter=meter,
                            duration=studio_duration,
                        )
                    except Exception:
                        studio_chords = []
                # Studio guitar track can be rendered as a 6-line TAB track
                # (default) while the remaining lanes stay in the ABC staff.
                # Always rebuild the ABC without Guitar for guitar=tab when
                # studio_tracks.json exists, even if the cleaned guitar lane
                # is empty, so stale stored ABCs cannot bring a duplicate or
                # generated Guitar staff back.
                if guitar_view == "tab" and tracks:
                    abc_text, abc_meta = studio_engine.build_studio_staff_abc(
                        {
                            "Vocal": studio_lanes.get("vocal") or [],
                            "RH": studio_lanes.get("piano_r") or [],
                            "LH": studio_lanes.get("piano_l") or [],
                            "Bass": studio_lanes.get("bass") or [],
                            "Electronic": studio_lanes.get("electronic") or [],
                        },
                        context, studio_duration,
                        title=meta.get("title") or "Studio - Piano / Guitar / Bass / Drum",
                        measure_bounds=pe.load_measure_bounds(music_dir),
                    )
                    abc_meta.update({
                        "title": meta.get("title") or abc_meta.get("title"),
                        "engine": "studio",
                        "drums": meta.get("drums"),
                    })
                    meta = abc_meta
                    abc_text = abc_text
                    abc_path = None
                else:
                    abc_text = None
        elif mode == "sheet":
            meta = build_sheet_staff(music_dir)
            abc_path = music_dir / "sheet_staff.abc"
            audio_mode = "sheet"
            abc_text = None
        else:
            if not (music_dir / "piano_A_notes.json").exists():
                raise HTTPException(
                    404, f"Piano artifacts for mode {mode} not found")
            upper = mode.upper()
            meta_path = music_dir / f"piano_{upper}_staff_events.json"
            meta = {}
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}
            if int(meta.get("version") or 0) < 7:
                meta = rebuild_piano_staff(music_dir, upper)
            abc_path = music_dir / f"piano_{upper}_staff.abc"
            audio_mode = mode
            abc_text = None
            metrics_path = music_dir / "piano_metrics.json"
            if metrics_path.exists():
                try:
                    metrics = json.loads(
                        metrics_path.read_text(encoding="utf-8"))
                except Exception:
                    metrics = {}

        if abc_text is None:
            if not abc_path or not abc_path.exists():
                raise HTTPException(404, f"Staff artifacts for mode {mode} not found")
            abc_text = abc_path.read_text(encoding="utf-8")
        payload = {
            "session": session,
            "mode": mode,
            "title": meta.get("title"),
            "engine": meta.get("engine"),
            "duration": meta.get("duration", duration),
            "tempo": meta.get("tempo"),
            "meter": meta.get("meter"),
            "key": meta.get("key"),
            "bars": meta.get("bars"),
            "bar_seconds": meta.get("bar_seconds"),
            "measures": meta.get("measures", []),
            "bass_details": meta.get("bass_details", []),
            "abc": abc_text,
            "parts": meta.get("parts", []),
            "audio_url": audio_url or f"/piano-view/audio/{audio_mode}?session={session}",
            "metrics": metrics,
        }
        if tab_payload is not None:
            payload["tab"] = tab_payload
        if drums_payload is not None:
            payload["drums"] = drums_payload
        if studio_lanes is not None:
            payload["lanes"] = studio_lanes
        if studio_stems is not None:
            payload["stems"] = studio_stems
        if studio_chords is not None:
            payload["chords"] = studio_chords
        return payload

    @app.get("/piano-staff/data")
    async def piano_staff_data(session: str = "e58dd3f11a2f",
                               mode: str = "a",
                               guitar: str = "tab"):
        return JSONResponse(await asyncio.to_thread(
            _staff_payload, session, mode, guitar))

    # Audio endpoint used by /piano-staff (legacy /piano-view path kept).
    @app.get("/piano-view/audio/{mode}")
    async def piano_view_audio(mode: str, session: str = "e58dd3f11a2f"):
        music_dir = _music_output_dir / session
        if not music_dir.exists():
            raise HTTPException(404, f"Session {session} not found")
        if mode == "b":
            target = music_dir / "piano_B.wav"
            if not target.is_file():
                raise HTTPException(404, "B render not found")
            return FileResponse(target, media_type="audio/wav")
        if mode in ("a", "sheet"):
            audio_files = _original_audio_files(music_dir)
            if not audio_files:
                if mode == "a" and (music_dir / "piano_A_synth.wav").is_file():
                    audio_files = [music_dir / "piano_A_synth.wav"]
                else:
                    raise HTTPException(404, "No audio file in session")
            audio = audio_files[0]
            mime = {".mp3": "audio/mpeg", ".wav": "audio/wav",
                    ".flac": "audio/flac", ".ogg": "audio/ogg",
                    ".m4a": "audio/mp4"}.get(audio.suffix.lower(),
                                             "application/octet-stream")
            return FileResponse(audio, media_type=mime)
        raise HTTPException(404, "mode must be a, b or sheet")

    # ABCJS bundle used by /piano-staff (legacy /score-demo path kept).
    @app.get("/score-demo/abcjs.js")
    async def score_demo_abcjs() -> FileResponse:
        path = (Path(__file__).resolve().parents[2] / "render_assets"
                / "abcjs-basic-min.js")
        return FileResponse(path, media_type="application/javascript")

    @app.get("/i18n.js", include_in_schema=False)
    async def i18n_script() -> FileResponse:
        path = Path(__file__).parent / "templates" / "i18n.js"
        return FileResponse(path, media_type="application/javascript")

    @app.get("/i18n/{lang}.md", include_in_schema=False)
    async def i18n_markdown(lang: str) -> FileResponse:
        lang = lang.lower()
        if lang == "zh":
            lang = "cn"
        if lang not in ("en", "cn"):
            raise HTTPException(404, "unknown language")
        path = Path(__file__).parent / "templates" / "i18n" / f"{lang}.md"
        if not path.is_file():
            raise HTTPException(404, "language file not found")
        return FileResponse(path, media_type="text/markdown; charset=utf-8")

    @app.get("/client", include_in_schema=False, response_class=HTMLResponse)
    async def client() -> HTMLResponse:
        return HTMLResponse(_CLIENT_HTML, headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        # keep browser consoles clean: the tab icon is served inline
        svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'>"
               "<text y='13' font-size='13'>🎵</text></svg>")
        return Response(svg, media_type="image/svg+xml")

    @app.get("/sitemap.xml")
    async def sitemap(request: Request) -> Response:
        base = str(request.base_url).rstrip("/")
        urls = ["/docs", "/api", "/client"]
        if has_music:
            urls += ["/v1/audio/music/transcriptions", "/v1/audio/music/upload"]
        items = "".join(
            f"<url><loc>{base}{path}</loc><changefreq>monthly</changefreq></url>"
            for path in urls
        )
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
            + items
            + "</urlset>"
        )
        return Response(content=xml, media_type="application/xml")

    @app.get("/robots.txt")
    async def robots(request: Request) -> Response:
        base = str(request.base_url).rstrip("/")
        content = f"User-agent: *\nAllow: /\nSitemap: {base}/sitemap.xml\n"
        return Response(content=content, media_type="text/plain")

    @app.get("/api")
    async def api_index() -> JSONResponse:
        routes = {
            "health": "/health",
            "models": "/v1/models",
            "demo": "/",
            "client": "/client",
        }
        if _has_asr:
            routes["transcriptions"] = "/v1/audio/transcriptions"
        if has_music:
            routes["music_transcriptions"] = "/v1/audio/music/transcriptions"
        if is_music or vx is None:
            model_type = "music"
        elif has_music:
            model_type = "asr+music"
        else:
            model_type = "asr"
        return JSONResponse(
            {
                "name": "VeloxVoice",
                "model_type": model_type,
                "routes": routes,
                "docs": "/docs",
                "openapi": "/openapi.json",
            }
        )

    return app


_CLIENT_HTML_PATH = Path(__file__).parent / "templates" / "music_client.html"
_CLIENT_HTML = _CLIENT_HTML_PATH.read_text(encoding="utf-8") if _CLIENT_HTML_PATH.exists() else "<html><body>music_client.html not found</body></html>"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run VeloxVoice SGLang-Omni ASR server")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--base-model-dir", default="",
                    help="MERT-v2-FullSong encoder dir (music recognition)")
    ap.add_argument("--music-model-dir", default="",
                    help="SheetSage2 checkpoint dir (music recognition); "
                         "requires --base-model-dir")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--precision",
        default="bf16",
        choices=("fp16", "bf16", "fp32"),
        help="model precision; env VELOXVOICE_PRECISION overrides it "
             "(fp16=fp32 weights+autocast, fp32=high-precision, bf16=default)",
    )
    ap.add_argument("--pool-seconds", type=float, default=20.0)
    ap.add_argument("--no-graphs", action="store_true")
    args = ap.parse_args()

    import uvicorn

    app = create_app(
        model_dir=args.model_dir,
        music_model_dir=args.music_model_dir or None,
        base_model_dir=args.base_model_dir or None,
        device=args.device,
        precision=args.precision,
        enable_graphs=not args.no_graphs,
        pool_seconds=args.pool_seconds,
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ws_per_message_deflate=False,
        ws_max_size=64 * 1024 * 1024,
        ws_max_queue=256,
    )


if __name__ == "__main__":
    main()
