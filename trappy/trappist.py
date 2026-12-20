"""Client of the TrappistAI agent API. Every paid call goes through x402."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from . import casper, x402
from .config import Settings

log = logging.getLogger(__name__)


class TrappistError(Exception):
    """The API refused or failed. The message is safe to show to the user."""


def _detail(response: httpx.Response) -> str:
    """The server's explanation of an error, whatever its format"""
    try:
        body = response.json()
        detail = body.get("detail", body) if isinstance(body, dict) else body
        return detail if isinstance(detail, str) else str(detail)
    except ValueError:
        return response.text.strip()[:300] or f"HTTP {response.status_code}"


@dataclass(frozen=True)
class Image:
    url: str
    cost_usd: float
    payment_tx: str


@dataclass(frozen=True)
class RemovedBackground:
    url: str
    cost_usd: float
    payment_tx: str


@dataclass(frozen=True)
class JobResult:
    job_id: str
    cost_usd: float
    payment_tx: str
    note: str


@dataclass(frozen=True)
class TTSResult:
    audio_b64: str
    voice: str
    cost_usd: float
    payment_tx: str


class TrappistClient:
    def __init__(self, settings: Settings, key: casper.CasperKey, http: httpx.AsyncClient | None = None,
                 node_urls: dict | None = None):
        self.settings = settings
        self.key = key
        self.http = http or httpx.AsyncClient(timeout=180)
        self.node_urls = node_urls
        self.payments: list[tuple[x402.Offer, str]] = []  # every payment made, for the user's receipts

    def _record(self, offer: x402.Offer, deploy_hash: str) -> None:
        self.payments.append((offer, deploy_hash))

    async def _deny(self, offer: x402.Offer) -> bool:
        return False

    async def _post(self, path: str, payload: dict, approve: x402.Approve | None = None) -> dict:
        response = await x402.paid_post(
            self.http, f"{self.settings.trappist_api}{path}", payload, self.key,
            max_usd=self.settings.max_x402_usd, auto_pay_usd=self.settings.auto_pay_usd,
            approve=approve or self._deny, node_urls=self.node_urls, on_payment=self._record,
        )
        if response.status_code != 200:
            raise TrappistError(_detail(response))
        return response.json()

    async def generate_image(self, prompt: str, approve: x402.Approve | None = None) -> Image:
        """Generate an image (paid with x402). Returns its URL."""
        body = await self._post(
            "/api/v1/agent/generate/image", {"prompt": prompt, "wallet": self.key.public_key_hex}, approve
        )
        return Image(url=body["url"], cost_usd=float(body.get("costUsd", 0)), payment_tx=str(body.get("transaction", "")))

    async def edit_image(self, image_url: str, prompt: str, approve: x402.Approve | None = None) -> Image:
        """Edit an image with FLUX Kontext Dev (paid with x402, ~$0.02). Returns the edited image URL."""
        body = await self._post(
            "/api/v1/agent/edit-image",
            {"prompt": prompt, "wallet": self.key.public_key_hex, "image_url": image_url}, approve,
        )
        return Image(url=body["url"], cost_usd=float(body.get("costUsd", 0)), payment_tx=str(body.get("transaction", "")))

    async def upload_image(self, image_base64: str) -> str:
        """Upload an image (base64) to get an https URL. Tries TrappistAI first, then free hosts."""
        import base64 as _b64
        image_bytes = _b64.b64decode(image_base64)
        # Try TrappistAI upload-image endpoint first
        try:
            response = await self.http.post(
                f"{self.settings.trappist_api}/api/v1/agent/upload-image",
                json={"wallet": self.key.public_key_hex, "image_base64": image_base64},
                timeout=60,
            )
            if response.status_code == 200:
                return response.json()["url"]
        except Exception:
            pass  # Render not deployed yet, fall through to free host
        # Fallback: upload to 0x0.st (free, no API key needed)
        try:
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp.write(image_bytes)
                tmp_path = tmp.name
            with open(tmp_path, "rb") as f:
                response = await self.http.post(
                    "https://0x0.st", files={"file": ("photo.jpg", f, "image/jpeg")}, timeout=60,
                )
            os.unlink(tmp_path)
            if response.status_code == 200 and response.text.strip().startswith("https://"):
                return response.text.strip()
        except Exception:
            pass
        # Last fallback: catbox.moe (free, no API key)
        try:
            response = await self.http.post(
                "https://catbox.moe/user/api.php",
                data={"reqtype": "fileupload", "fileToUpload": image_bytes},
                timeout=60,
            )
            if response.status_code == 200 and response.text.strip().startswith("https://"):
                return response.text.strip()
        except Exception:
            pass
        raise TrappistError("Could not upload the image (all hosts failed)")

    async def reupload_permanent(self, url: str) -> str:
        """Download a file from a temporary URL (e.g. WaveSpeed CloudFront) and re-upload it
        to the TrappistAI backend (R2/CloudFront) for a permanent URL that never expires.
        Returns the permanent URL, or the original URL on failure."""
        try:
            # Download the file
            resp = await self.http.get(url, timeout=120)
            if resp.status_code != 200:
                return url  # fallback to original
            content = resp.content
            # Detect extension from URL
            ext = ".mp4" if ".mp4" in url else ".mp3" if ".mp3" in url else ".png" if ".png" in url else ".jpg"
            return await self._upload_to_backend(content, ext)
        except Exception as exc:
            log.warning("reupload_permanent failed for %s: %s", url, exc)
            return url

    async def reupload_permanent_bytes(self, data: bytes, ext: str = ".mp3") -> str:
        """Upload raw bytes to the TrappistAI backend for a permanent URL. Returns the URL."""
        return await self._upload_to_backend(data, ext)

    async def _upload_to_backend(self, data: bytes, ext: str) -> str:
        """Upload bytes to the TrappistAI backend (R2/CloudFront). Returns the permanent URL.
        Falls back to catbox.moe if the backend is not available."""
        # Try TrappistAI upload-asset endpoint first
        try:
            import base64 as _b64
            b64 = _b64.b64encode(data).decode()
            response = await self.http.post(
                f"{self.settings.trappist_api}/api/v1/agent/upload-asset",
                json={"wallet": self.key.public_key_hex, "image_base64": b64, "ext": ext},
                timeout=120,
            )
            if response.status_code == 200:
                result = response.json()
                if "url" in result:
                    return result["url"]
        except Exception as exc:
            log.warning("backend upload failed: %s", exc)
        # Fallback: catbox.moe
        try:
            upload_resp = await self.http.post(
                "https://catbox.moe/user/api.php",
                data={"reqtype": "fileupload"},
                files={"fileToUpload": (f"asset{ext}", data)},
                timeout=120,
            )
            if upload_resp.status_code == 200:
                catbox_url = upload_resp.text.strip()
                if catbox_url.startswith("https://"):
                    return catbox_url
            log.warning("catbox upload failed: HTTP %s", upload_resp.status_code)
        except Exception as exc:
            log.warning("catbox upload error: %s", exc)
        raise TrappistError("Could not upload asset (backend and catbox both failed)")

    async def remove_background(self, image_url: str, approve: x402.Approve | None = None) -> RemovedBackground:
        """Remove the background of an image (paid with x402, ~$0.015). Returns a transparent PNG URL."""
        body = await self._post(
            "/api/v1/agent/remove-background",
            {"imageUrl": image_url, "wallet": self.key.public_key_hex}, approve,
        )
        return RemovedBackground(
            url=body["url"], cost_usd=float(body.get("costUsd", 0)), payment_tx=str(body.get("transaction", "")),
        )

    async def generate_music(self, lyrics: str = "", tags: str = "electronic, dark, cinematic",
                              quality: str = "hm", approve: x402.Approve | None = None) -> JobResult:
        """Generate music with HeartMuLa or MiniMax (paid with x402, ~$0.35). Returns a job_id."""
        body = await self._post(
            "/api/v1/agent/generate/music",
            {"lyrics": lyrics, "tags": tags, "quality": quality, "wallet": self.key.public_key_hex}, approve,
        )
        return JobResult(job_id=body.get("job_id", ""), cost_usd=float(body.get("costUsd", 0)),
                         payment_tx=str(body.get("transaction", "")),
                         note=body.get("note", "Music generation started. Poll the job_id."))

    async def generate_3d(self, image_url: str, with_texture: bool = False,
                           approve: x402.Approve | None = None) -> JobResult:
        """Generate a 3D model from an image (paid with x402, ~$0.50-$0.75). Returns a job_id."""
        body = await self._post(
            "/api/v1/agent/generate/3d",
            {"imageUrl": image_url, "withTexture": with_texture, "wallet": self.key.public_key_hex}, approve,
        )
        return JobResult(job_id=body.get("job_id", ""), cost_usd=float(body.get("costUsd", 0)),
                         payment_tx=str(body.get("transaction", "")),
                         note=body.get("note", "3D generation started. Poll the job_id."))

    async def generate_video(self, prompt: str, image_url: str = "", duration: int = 5,
                              aspect_ratio: str = "16:9", audio: bool = True,
                              approve: x402.Approve | None = None) -> JobResult:
        """Generate a video with Seedance 1.5 (paid with x402, ~$0.50-$1). Returns a job_id."""
        payload = {"prompt": prompt, "duration": duration, "aspectRatio": aspect_ratio,
                   "audio": audio, "wallet": self.key.public_key_hex}
        if image_url:
            payload["imageUrl"] = image_url
        body = await self._post("/api/v1/agent/generate/video", payload, approve)
        return JobResult(job_id=body.get("job_id", ""), cost_usd=float(body.get("costUsd", 0)),
                         payment_tx=str(body.get("transaction", "")),
                         note=body.get("note", "Video generation started. Poll the job_id."))

    async def tts(self, text: str, voice: str = "", approve: x402.Approve | None = None) -> TTSResult:
        """Text-to-speech with Edge TTS (paid with x402, ~$0.005). Returns base64 MP3."""
        payload = {"text": text, "wallet": self.key.public_key_hex}
        if voice:
            payload["voice"] = voice
        body = await self._post("/api/v1/agent/tts", payload, approve)
        return TTSResult(audio_b64=body.get("audioBase64", ""), voice=body.get("voice", ""),
                         cost_usd=float(body.get("costUsd", 0)),
                         payment_tx=str(body.get("transaction", "")))

    async def poll_job(self, job_id: str) -> dict:
        """Poll a job status. Returns {status, result, error}."""
        try:
            response = await self.http.get(
                f"{self.settings.trappist_api}/api/jobs/{job_id}", timeout=30,
            )
            if response.status_code == 200:
                return response.json()
            return {"status": "error", "error": f"HTTP {response.status_code}"}
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    async def create_token(self, network: str, fields: dict, approve: x402.Approve | None = None) -> dict:
        """Ask for the UNSIGNED creation transaction (on mainnet the service is paid with x402)"""
        payload = {"network": network, "sender": self.key.public_key_hex, **fields}
        return await self._post("/api/v1/agent/create-token", payload, approve)

    async def token_status(self, network: str, tx_hash: str, symbol: str) -> dict:
        response = await self.http.get(
            f"{self.settings.trappist_api}/api/v1/agent/create-token/status/{tx_hash}",
            params={"network": network, "symbol": symbol},
        )
        if response.status_code != 200:
            raise TrappistError(_detail(response))
        return response.json()
