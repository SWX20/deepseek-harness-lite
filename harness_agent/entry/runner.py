"""非交互式单题 Runner 入口，兼容评测框架标准输入输出协议。"""

import argparse
import asyncio
import base64
import io
import json
import mimetypes
import os
import re
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from harness_agent.utils.http import create_ssl_context

from harness_agent.bootstrap import Runtime, build_runtime_async
from harness_agent.config import load_settings

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None

_ATTACHMENT_LINK = re.compile(r"!?\[(附件\s*\d+)\]\(([^)]+)\)")
_MAX_TRACE_BYTES = 4 * 1024 * 1024
_MAX_ANSWER_BYTES = 1024 * 1024
_MAX_SINGLE_TOOL_RESULT_CHARS = 18_000
_TRACE_TRUNCATED_SUFFIX = "\n...[轨迹记录已截断]"
_MAX_ATTACHMENT_BYTES = 8 * 1024 * 1024
_ATTACHMENT_IMAGE_MAX_BYTES = 300 * 1024
_ATTACHMENT_IMAGE_MAX_DIMENSION = 1536
_ATTACHMENT_IMAGE_QUALITY = 85


class RunnerTraceRecorder:
    """记录符合评测 Runner 规范、可回放的消息与工具调用 JSONL 轨迹。"""

    def __init__(
        self,
        path: Path,
        credential: str,
        attachment_urls: dict[str, str],
        data_urls: dict[str, str] | None = None,
    ) -> None:
        self._path = path
        self._credential = credential
        self._attachment_urls = attachment_urls
        # 内联图片的 data URL 也不能进入调试轨迹，只保留附件标签。
        self._data_urls = data_urls or {}
        self._sequence = 0
        self._seen_messages: set[str] = set()
        self._system_written = False
        self._last_role: str | None = None
        self._pending_tools: dict[str, dict[str, Any]] = {}
        self._turn = 1
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.touch()

    @property
    def path(self) -> str:
        """返回当前轨迹文件路径。"""

        return str(self._path)

    def _clean(self, value: Any) -> Any:
        """递归脱敏凭据和私有附件链接，避免敏感信息落盘。"""

        if isinstance(value, str):
            cleaned = _ATTACHMENT_LINK.sub(
                lambda match: f"[{match.group(1)}]",
                value,
            )
            if self._credential:
                cleaned = cleaned.replace(self._credential, "***REDACTED***")
            for url, label in self._attachment_urls.items():
                cleaned = cleaned.replace(url, f"[{label}]")
            for url, label in self._data_urls.items():
                cleaned = cleaned.replace(url, f"[{label}]")
            return cleaned
        if isinstance(value, dict):
            return {key: self._clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._clean(item) for item in value]
        return value

    def _serialize_within_budget(
        self,
        record: dict[str, Any],
        remaining_bytes: int,
    ) -> str | None:
        """在剩余字节预算内序列化单条轨迹记录，超限时尽量截断大文本而非直接失败。"""

        serialized = json.dumps(record, ensure_ascii=False) + "\n"
        if len(serialized.encode("utf-8")) <= remaining_bytes:
            return serialized

        text_key = "result" if record.get("role") == "tool" else "content"
        original_text = record.get(text_key)
        if not isinstance(original_text, str):
            return None

        # 先验证仅保留截断后缀时是否仍能放入剩余空间。
        minimal_record = dict(record)
        minimal_record[text_key] = _TRACE_TRUNCATED_SUFFIX.lstrip()
        minimal_serialized = json.dumps(minimal_record, ensure_ascii=False) + "\n"
        if len(minimal_serialized.encode("utf-8")) > remaining_bytes:
            empty_record = dict(record)
            empty_record[text_key] = ""
            empty_serialized = json.dumps(empty_record, ensure_ascii=False) + "\n"
            if len(empty_serialized.encode("utf-8")) <= remaining_bytes:
                return empty_serialized
            return None

        # 二分查找可放入剩余字节预算的最大前缀长度。
        low = 0
        high = len(original_text)
        best = minimal_serialized
        while low <= high:
            mid = (low + high) // 2
            candidate = dict(record)
            candidate[text_key] = original_text[:mid].rstrip() + _TRACE_TRUNCATED_SUFFIX
            candidate_serialized = json.dumps(candidate, ensure_ascii=False) + "\n"
            if len(candidate_serialized.encode("utf-8")) <= remaining_bytes:
                best = candidate_serialized
                low = mid + 1
            else:
                high = mid - 1
        return best

    def _write(
        self,
        role: str,
        content: str,
        *,
        turn: int | None = None,
        **fields: Any,
    ) -> None:
        """写入单条脱敏后的 JSONL 轨迹，并严格控制单文件大小不超过 4 MiB。"""

        record: dict[str, Any] = {
            "seq": self._sequence,
            "turn": self._turn if turn is None else turn,
            "time": int(time.time() * 1000),
            "role": role,
        }
        if role != "tool":
            record["content"] = self._clean(content)
        record.update(self._clean(fields))
        # end_time 在进入 _write 前计算，极端情况下可能早于本次记录时间。
        if isinstance(record.get("end_time"), int) and record["end_time"] < record["time"]:
            record["end_time"] = record["time"]

        if role == "tool" and isinstance(record.get("result"), str):
            result_text = record["result"]
            if len(result_text) > _MAX_SINGLE_TOOL_RESULT_CHARS:
                record["result"] = (
                    result_text[:_MAX_SINGLE_TOOL_RESULT_CHARS].rstrip()
                    + _TRACE_TRUNCATED_SUFFIX
                )

        current_size = self._path.stat().st_size
        remaining_bytes = _MAX_TRACE_BYTES - current_size
        serialized = self._serialize_within_budget(record, remaining_bytes)
        if serialized is None:
            raise RuntimeError("trace JSONL 超过 4 MiB")
        with self._path.open("a", encoding="utf-8") as trace:
            trace.write(serialized)
        self._last_role = role
        self._sequence += 1

    def ensure_final_assistant(self, answer: str) -> None:
        """确保成功结束的任务轨迹以 assistant 消息收尾，避免平台评判异常。"""

        if self._last_role != "assistant":
            self._write("assistant", answer)

    async def emit(self, event: str, **payload: Any) -> None:
        """消费 Agent 内部生命周期事件，转换为回放轨迹记录。"""

        if event == "agent.turn.started":
            self._turn = 1
        elif event == "model.prompt":
            for message in payload.get("messages", []):
                role = message.get("role")
                if role not in {"system", "user", "context"}:
                    continue
                if role == "system" and self._system_written:
                    continue
                signature = json.dumps(message, ensure_ascii=False, sort_keys=True)
                if signature in self._seen_messages:
                    continue
                self._seen_messages.add(signature)
                if role == "system":
                    self._system_written = True
                turn = 0 if role == "system" else self._turn
                content = message.get("content") or ""
                self._write(role, content, turn=turn)
        elif event == "model.response":
            calls = payload.get("tool_calls") or []
            self._write("assistant", payload.get("content") or "")
            signature = json.dumps(
                {
                    "role": "assistant",
                    "content": payload.get("content"),
                    "tool_calls": calls,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            self._seen_messages.add(signature)
            for call in calls:
                self._pending_tools[str(call.get("id", ""))] = {
                    "name": call.get("name", ""),
                    "arguments": call.get("arguments") or {},
                }
        elif event == "tool.call":
            call_id = str(payload.get("call_id", ""))
            self._pending_tools[call_id] = {
                "name": payload.get("tool_name", ""),
                "arguments": payload.get("arguments") or {},
            }
        elif event == "tool.result":
            call_id = str(payload.get("call_id", ""))
            tool = self._pending_tools.pop(
                call_id,
                {"name": payload.get("tool_name", ""), "arguments": {}},
            )
            self._write(
                "tool",
                payload.get("content") or "",
                name=tool["name"],
                arguments=tool["arguments"],
                result=self._clean(payload.get("content") or ""),
                end_time=int(time.time() * 1000),
            )
        elif event == "tool.skipped":
            call_id = str(payload.get("call_id", ""))
            tool = self._pending_tools.pop(
                call_id,
                {"name": payload.get("tool_name", ""), "arguments": {}},
            )
            reason = str(payload.get("reason", "工具调用被跳过"))
            self._write(
                "tool",
                reason,
                name=tool["name"],
                arguments=tool["arguments"],
                result=reason,
                end_time=int(time.time() * 1000),
            )

    async def exception(self, exc: BaseException, **context: Any) -> None:
        """记录运行期异常到轨迹上下文。"""

        self._write("context", f"{exc.__class__.__name__}: {exc}")


def build_parser() -> argparse.ArgumentParser:
    """构造非交互式 Runner 命令行解析器。"""

    parser = argparse.ArgumentParser(
        description="针对 OpenAI 兼容 Chat Completions 接口执行单题非交互式任务。"
    )
    parser.add_argument("--baseurl", required=True, help="模型 API 基础地址，例如 https://host/v1")
    parser.add_argument("--key", required=True, help="模型 API 凭据")
    parser.add_argument(
        "--trace-dir",
        default=None,
        help=(
            "Runner JSONL 轨迹目录；默认 logs/traces。"
            "评估平台要求轨迹放在当前目录时可传 .，或设置 HARNESS_RUNNER_TRACE_DIR=."
        ),
    )
    parser.add_argument("command", choices=["prompt"], help="执行单条提示词任务")
    parser.add_argument("prompt", help="作为单个参数传入的完整提示词文本")
    return parser


def _redact(text: str, credential: str) -> str:
    """脱敏输出文本中的凭据。"""

    return text.replace(credential, "***REDACTED***") if credential else text


def _optimize_attachment_image(
    content: bytes,
    content_type: str,
) -> tuple[bytes, str]:
    """压缩超大附件图片；Pillow 不可用时保留原始字节。"""

    if Image is None or ImageOps is None:
        return content, content_type

    try:
        with Image.open(io.BytesIO(content)) as image:
            width, height = image.size
            if (
                len(content) <= _ATTACHMENT_IMAGE_MAX_BYTES
                and max(width, height) <= _ATTACHMENT_IMAGE_MAX_DIMENSION
            ):
                return content, content_type

            image = ImageOps.exif_transpose(image)
            image.thumbnail(
                (_ATTACHMENT_IMAGE_MAX_DIMENSION, _ATTACHMENT_IMAGE_MAX_DIMENSION),
                Image.Resampling.LANCZOS,
            )
            preserve_alpha = image.mode in {"RGBA", "LA", "PA"} or (
                image.mode == "P" and "transparency" in image.info
            )
            output = io.BytesIO()
            if preserve_alpha:
                image.save(output, format="PNG", optimize=True)
                optimized_content_type = "image/png"
            else:
                image.convert("RGB").save(
                    output,
                    format="JPEG",
                    quality=_ATTACHMENT_IMAGE_QUALITY,
                    optimize=True,
                )
                optimized_content_type = "image/jpeg"
            optimized = output.getvalue()
            if not optimized:
                return content, content_type
            return optimized, optimized_content_type
    except Exception:
        return content, content_type


async def _inline_attachments(
    prompt: str,
    attachment_urls: dict[str, str],
) -> tuple[str, dict[str, str]]:
    """把平台图片下载为 data URL，避免模型服务再次访问临时 HTTPS 地址。"""

    if not attachment_urls:
        return prompt, {}

    timeout = aiohttp.ClientTimeout(total=20)
    data_urls: dict[str, str] = {}
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(ssl=create_ssl_context()),
        trust_env=True,
    ) as session:
        for url, label in attachment_urls.items():
            if url.startswith("data:image/"):
                continue
            try:
                async with session.get(url, timeout=timeout) as response:
                    response.raise_for_status()
                    content = await response.read()
                    content_type = (
                        response.headers.get("Content-Type", "").split(";", 1)[0].strip()
                    )
                    if len(content) > _MAX_ATTACHMENT_BYTES:
                        raise ValueError("附件超过 8 MiB")
                    if not content_type.startswith("image/"):
                        content_type = (
                            mimetypes.guess_type(urlsplit(url).path)[0] or ""
                        )
                    if not content_type.startswith("image/"):
                        raise ValueError("附件不是图片")
                    content, content_type = _optimize_attachment_image(
                        content,
                        content_type,
                    )
                    encoded = base64.b64encode(content).decode("ascii")
                    data_url = f"data:{content_type};base64,{encoded}"
            except Exception as exc:
                print(
                    f"[dsh] 附件内联失败，将保留原地址: {exc}",
                    file=sys.stderr,
                )
                continue
            data_urls[data_url] = label
            prompt = prompt.replace(
                f"![{label}]({url})",
                f"![{label}]({data_url})",
            ).replace(
                f"[{label}]({url})",
                f"[{label}]({data_url})",
            )
    return prompt, data_urls


async def _run(args: argparse.Namespace) -> int:
    """执行单题任务，按约定输出标记包裹的 JSON 结果并保留调试轨迹。"""

    credential = args.key
    if not credential.strip():
        print("--key 不能为空", file=sys.stderr)
        return 2

    prompt = args.prompt
    if not args.baseurl.strip():
        print("--baseurl 不能为空", file=sys.stderr)
        return 2
    attachment_urls: dict[str, str] = {}

    def redact_attachment(match: re.Match[str]) -> str:
        label, url = match.groups()
        attachment_urls[url] = label
        return f"[{label}]({url})"

    _ATTACHMENT_LINK.sub(redact_attachment, prompt)
    base_settings = load_settings()
    settings = base_settings.model_copy(
        update={
            "llm_provider": "openai_compatible",
            "openai_compatible_base_url": args.baseurl.rstrip("/"),
            "openai_compatible_api_key": credential,
            "llm_max_tokens": min(max(base_settings.llm_max_tokens, 1536), 2048),
            "llm_timeout_seconds": max(base_settings.llm_timeout_seconds, 100.0),
            "llm_max_retries": min(base_settings.llm_max_retries, 1),
            "crawler_max_chars": max(base_settings.crawler_max_chars, 12000),
            # Runner 由 Agent 按需抓取目标页，关闭自动预读以避免搜索后的隐式抓取耗尽平台时限。
            "websearch_prefetch_results": 0,
            "websearch_prefetch_max_chars": min(base_settings.websearch_prefetch_max_chars, 2000),
            "websearch_timeout_seconds": min(base_settings.websearch_timeout_seconds, 12.0),
            "websearch_max_retries": min(base_settings.websearch_max_retries, 1),
            "agent_max_context_chars": min(base_settings.agent_max_context_chars, 32000),
            "agent_max_search_calls": max(base_settings.agent_max_search_calls, 5),
            "agent_max_fetch_calls": min(base_settings.agent_max_fetch_calls, 2),
            "agent_max_steps": max(base_settings.agent_max_steps, 8),
            # 平台单题上限为 180 秒，留出上传和收尾余量。
            "agent_timeout_seconds": min(
                max(base_settings.agent_timeout_seconds, 150.0),
                165.0,
            ),
            "tool_preset": "runner",
            "agent_verify_answers": True,
            "agent_verify_min_tool_calls": 1,
            "agent_verify_min_chars": min(
                base_settings.agent_verify_min_chars,
                80,
            ),
            "agent_verify_links": False,
        }
    )
    runtime: Runtime | None = None
    trace_dir_value = (
        args.trace_dir
        or os.environ.get("HARNESS_RUNNER_TRACE_DIR")
        or "logs/traces"
    )
    trace_dir = Path(trace_dir_value).expanduser()
    if not trace_dir.is_absolute():
        trace_dir = Path.cwd() / trace_dir
    trace_path = trace_dir / f"trace-{uuid.uuid4().hex}.jsonl"
    runner_home = Path(
        os.environ.get("HARNESS_BENCH_HOME")
        or Path.home() / ".harness-bench" / "runner"
    ).expanduser()
    debug_trace_path = runner_home / "debug-traces" / trace_path.name
    try:
        runtime = await build_runtime_async(
            settings,
            initialize_storage=False,
            log_redact_values=(credential,),
        )
        runtime.agent.config = runtime.agent.config.model_copy(
            update={"max_searches_per_turn": 1}
        )
        runtime.agent.services["runner_working_dir"] = Path.cwd()
        runtime.agent.services["runner_outputs"] = []
        prompt, data_urls = await _inline_attachments(prompt, attachment_urls)
        runtime.agent.services["runner_attachment_urls"] = {
            *attachment_urls,
            *data_urls,
        }
        tracer = RunnerTraceRecorder(
            trace_path,
            credential,
            attachment_urls,
            data_urls=data_urls,
        )
        runtime.agent.trace_factory = lambda session_id: tracer
        result = await runtime.agent.run(prompt)
        if len(result.answer.encode("utf-8")) > _MAX_ANSWER_BYTES:
            raise RuntimeError("answer 超过 1 MiB")
        if result.success:
            tracer.ensure_final_assistant(result.answer)
        payload = {
            "answer": _redact(result.answer, credential),
            "outputs": _redact_outputs(runtime.agent.services["runner_outputs"], credential),
            "trace": str(trace_path.resolve()),
        }
        print("<hb_result>")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        print("</hb_result>")
        return 0 if result.success else 2
    except Exception as exc:
        print(
            json.dumps(
                {
                    "error": _redact(str(exc), credential),
                    "exception_type": exc.__class__.__name__,
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1
    finally:
        try:
            if runtime is not None:
                await runtime.close()
        finally:
            if trace_path.is_file():
                try:
                    debug_trace_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    debug_trace_path.parent.chmod(0o700)
                    shutil.copy2(trace_path, debug_trace_path)
                    debug_trace_path.chmod(0o600)
                    print(
                        f"[dsh] 调试轨迹已保留: {debug_trace_path}",
                        file=sys.stderr,
                    )
                except OSError as exc:
                    print(
                        f"[dsh] 无法保留调试轨迹: {exc}",
                        file=sys.stderr,
                    )


def _redact_outputs(outputs: list[dict[str, str]], credential: str) -> list[dict[str, str]]:
    """脱敏产物摘要中的凭据字符串。"""

    return [
        {key: _redact(value, credential) for key, value in output.items()}
        for output in outputs
    ]


def main() -> int:
    """Runner CLI 同步入口。"""

    args = build_parser().parse_args()
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
