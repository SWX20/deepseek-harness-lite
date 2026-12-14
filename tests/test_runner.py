"""非交互式 Runner 入口测试。"""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web
from loguru import logger

from harness_agent.config import Settings
from harness_agent.entry.runner import RunnerTraceRecorder, _run, build_parser


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    """验证 Runner 协议输出、脱敏机制与轨迹截断保护。"""

    async def test_runner_writes_protocol_result_trace_and_artifact(self) -> None:
        """验证单题执行结果标记、调试轨迹留存与凭据脱敏。"""
        credential = "runner-secret-value"
        request_details: list[dict[str, object]] = []

        async def complete(request: web.Request) -> web.Response:
            request_details.append(
                {
                    "path": request.path,
                    "authorization": request.headers.get("Authorization"),
                    "payload": await request.json(),
                }
            )
            if len(request_details) == 1:
                return web.json_response(
                    {
                        "model": "runner-test",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "write-1",
                                            "type": "function",
                                            "function": {
                                                "name": "write_file",
                                                "arguments": json.dumps(
                                                    {
                                                        "path": "answer.txt",
                                                        "text": "19 与 23 的求和结果是 42",
                                                    },
                                                    ensure_ascii=False,
                                                ),
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                    }
                )
            return web.json_response(
                {
                    "model": "runner-test",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "42"},
                            "finish_reason": "stop",
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", complete)
        server = web.AppRunner(app)
        await server.setup()
        site = web.TCPSite(server, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        original_cwd = Path.cwd()

        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                os.chdir(temp_dir)
                log_dir = Path(temp_dir) / "logs"
                settings = Settings(
                    llm_model="runner-test",
                    llm_max_retries=0,
                    agent_verify_answers=False,
                    agent_verify_links=False,
                    log_dir=log_dir,
                )
                prompt = (
                    '核对发票金额。保留引号 "原样" 和换行。\n'
                    "![附件 1](https://example.org/invoice.png)"
                )
                args = build_parser().parse_args(
                    [
                        "--baseurl",
                        f"http://127.0.0.1:{port}/v1/",
                        "--key",
                        credential,
                        "prompt",
                        prompt,
                    ]
                )
                stdout = io.StringIO()
                stderr = io.StringIO()
                with patch("harness_agent.entry.runner.load_settings", return_value=settings):
                    with patch.dict(
                        os.environ,
                        {"HARNESS_BENCH_HOME": str(Path(temp_dir) / "bench-cache")},
                    ):
                        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                            exit_code = await _run(args)
                await logger.complete()

                self.assertEqual(exit_code, 0)
                self.assertEqual(len(request_details), 2)
                self.assertTrue(
                    all(item["path"] == "/v1/chat/completions" for item in request_details)
                )
                self.assertTrue(
                    all(
                        item["authorization"] == f"Bearer {credential}"
                        for item in request_details
                    )
                )
                first_payload = request_details[0]["payload"]
                self.assertEqual(
                    first_payload["messages"][-1]["content"],
                    [
                        {"type": "text", "text": '核对发票金额。保留引号 "原样" 和换行。\n'},
                        {"type": "text", "text": "附件 1"},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "https://example.org/invoice.png"
                            },
                        },
                    ],
                )
                self.assertIn("write_file", [tool["function"]["name"] for tool in first_payload["tools"]])
                self.assertEqual(
                    (Path(temp_dir) / "answer.txt").read_text(encoding="utf-8"),
                    "19 与 23 的求和结果是 42",
                )

                stdout_text = stdout.getvalue()
                self.assertEqual(stdout_text.count("<hb_result>"), 1)
                self.assertEqual(stdout_text.count("</hb_result>"), 1)
                result_json = stdout_text.split("<hb_result>", 1)[1].split(
                    "</hb_result>", 1
                )[0]
                result = json.loads(result_json)
                self.assertEqual(
                    set(result),
                    {"answer", "outputs", "trace"},
                )
                self.assertEqual(result["answer"], "42")
                self.assertEqual(
                    result["outputs"],
                    [
                        {
                            "path": "answer.txt",
                            "content": "已生成用户要求的 UTF-8 文本文件",
                        }
                    ],
                )
                trace_path = Path(result["trace"])
                self.assertTrue(trace_path.is_absolute())
                trace_lines = trace_path.read_text(encoding="utf-8").splitlines()
                trace = [json.loads(line) for line in trace_lines]
                self.assertGreaterEqual(len(trace), 4)
                self.assertTrue(
                    all(
                        {"seq", "turn", "time", "role"} <= record.keys()
                        for record in trace
                    )
                )
                self.assertTrue(
                    all(
                        ("content" not in record)
                        if record["role"] == "tool"
                        else ("content" in record)
                        for record in trace
                    )
                )
                self.assertEqual([record["seq"] for record in trace], list(range(len(trace))))
                self.assertTrue(all(isinstance(record["time"], int) for record in trace))
                self.assertIn("system", {record["role"] for record in trace})
                self.assertIn("user", {record["role"] for record in trace})
                self.assertIn("assistant", {record["role"] for record in trace})
                tool_record = next(record for record in trace if record["role"] == "tool")
                self.assertEqual(tool_record["name"], "write_file")
                self.assertEqual(tool_record["arguments"]["path"], "answer.txt")
                self.assertEqual(
                    set(tool_record),
                    {
                        "seq",
                        "turn",
                        "time",
                        "role",
                        "name",
                        "arguments",
                        "result",
                        "end_time",
                    },
                )
                trace_text = "\n".join(trace_lines)
                debug_trace_path = (
                    Path(temp_dir)
                    / "bench-cache"
                    / "debug-traces"
                    / trace_path.name
                )
                self.assertEqual(
                    debug_trace_path.read_text(encoding="utf-8"),
                    trace_path.read_text(encoding="utf-8"),
                )
                self.assertIn(str(debug_trace_path), stderr.getvalue())
                log_text = (log_dir / "app.log").read_text(encoding="utf-8")
                self.assertNotIn(credential, stdout_text)
                self.assertNotIn(credential, stderr.getvalue())
                self.assertNotIn(credential, trace_text)
                self.assertNotIn("https://example.org/invoice.png", trace_text)
                self.assertNotIn(credential, log_text)
        finally:
            os.chdir(original_cwd)
            await server.cleanup()

    def test_parser_requires_one_prompt_argument(self) -> None:
        """验证命令行参数解析器只接受单个完整提示词参数。"""

        parser = build_parser()
        args = parser.parse_args(
            ["--baseurl", "http://localhost/v1", "--key", "secret", "prompt", "line one\nline two"]
        )
        self.assertEqual(args.prompt, "line one\nline two")
        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "--baseurl",
                    "http://localhost/v1",
                    "--key",
                    "secret",
                    "prompt",
                    "two",
                    "arguments",
                ]
            )

    async def test_runner_trace_recorder_handles_empty_credential_and_truncates_large_tool_result(
        self,
    ) -> None:
        """空凭据不得破坏内容，且超大工具输出应安全截断避免超过 4 MiB 崩溃。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "trace.jsonl"
            recorder = RunnerTraceRecorder(trace_path, "", {})
            await recorder.emit("agent.turn.started")
            await recorder.emit(
                "model.prompt",
                messages=[{"role": "user", "content": "测试空凭据保留文本"}],
            )
            await recorder.emit(
                "tool.call",
                call_id="c1",
                tool_name="web_fetch",
                arguments={"url": "https://example.org"},
            )
            huge_content = "甲" * 1_600_000
            await recorder.emit(
                "tool.result",
                call_id="c1",
                tool_name="web_fetch",
                content=huge_content,
            )

            records = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(records[0]["content"], "测试空凭据保留文本")
            self.assertEqual(records[1]["role"], "tool")
            self.assertIn("轨迹记录已截断", records[1]["result"])
            self.assertLessEqual(trace_path.stat().st_size, 4 * 1024 * 1024)

    async def test_runner_trace_recorder_writes_system_message_only_once(self) -> None:
        """动态补充额度提示导致 system 文本微调时，轨迹文件中只能记录开头的唯一一条 system。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "trace-sys-once.jsonl"
            recorder = RunnerTraceRecorder(trace_path, "", {})
            await recorder.emit("agent.turn.started")
            await recorder.emit(
                "model.prompt",
                messages=[
                    {"role": "system", "content": "初始系统提示"},
                    {"role": "user", "content": "测试问题"},
                ],
            )
            await recorder.emit("model.response", content="", tool_calls=[])
            await recorder.emit(
                "model.prompt",
                messages=[
                    {"role": "system", "content": "初始系统提示（注意：搜索额度已用尽）"},
                    {"role": "user", "content": "测试问题"},
                ],
            )
            await recorder.emit("model.response", content="最终答复", tool_calls=[])

            records = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
            ]
            roles = [record["role"] for record in records]
            self.assertEqual(roles, ["system", "user", "assistant", "assistant"])
            self.assertEqual([record["seq"] for record in records], [0, 1, 2, 3])
            self.assertEqual(records[0]["content"], "初始系统提示")

    async def test_runner_trace_recorder_ensures_final_assistant_record(self) -> None:
        """轨迹若停在非 assistant 消息，ensure_final_assistant 应补写收尾 assistant 记录。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "trace-final-asst.jsonl"
            recorder = RunnerTraceRecorder(trace_path, "", {})
            await recorder.emit("agent.turn.started")
            await recorder.emit(
                "model.prompt",
                messages=[
                    {"role": "system", "content": "系统提示"},
                    {"role": "user", "content": "问题"},
                ],
            )
            recorder.ensure_final_assistant("兜底最终回复")

            records = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([record["role"] for record in records], ["system", "user", "assistant"])
            self.assertEqual(records[-1]["content"], "兜底最终回复")
            recorder.ensure_final_assistant("不应重复追加")
            records_after = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(records_after), 3)

    async def test_runner_trace_recorder_clamps_tool_end_time(self) -> None:
        """工具结束时间早于记录时间时应自动校正，避免平台判定轨迹格式错误。"""

        with tempfile.TemporaryDirectory() as temp_dir:
            trace_path = Path(temp_dir) / "trace-time.jsonl"
            recorder = RunnerTraceRecorder(trace_path, "", {})
            recorder._write(
                "tool",
                "ok",
                name="web_fetch",
                arguments={},
                result="ok",
                end_time=0,
            )
            record = json.loads(trace_path.read_text(encoding="utf-8").strip())

        self.assertEqual(record["end_time"], record["time"])


if __name__ == "__main__":
    unittest.main()
