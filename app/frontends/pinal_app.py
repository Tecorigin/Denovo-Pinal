"""Gradio frontend for Pinal de novo protein design from natural language.

Adds a task queue dashboard on top of the original single-request UI:
- each submission is one named task (optionally repeated several times)
- several tasks can be queued / run concurrently up to PINAL_FRONTEND_CONCURRENCY
- queued tasks show their queue position; running tasks show worker/time
- results are grouped by task name; tasks can be cleared one-by-one or all
"""

import json
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gradio as gr
import pandas as pd
import requests

from app import config
from app.common.formatting import (
    PINAL_ANNOTATIONS,
    strip_structure_tokens,
    write_tsv_temp,
)

SAMPLES = [
    ["Actin."],
    ["This is the protein's designated term, Malate dehydrogenase."],
    [
        "Catalysis is achieved through this protein's enzymatic function, "
        "facilitating the reaction: (S)-malate + NAD(+) = H(+) + NADH + oxaloacetate."
    ],
    [
        "The cofactor that is vital for the optimal functioning of this protein is zinc ion (Zn(2+)). "
        "This zinc ion binds to each subunit of the protein, contributing to its catalytic activity. "
        "Zinc is well-known for its role in stabilizing the structure of metalloenzymes, which is a "
        "category this protein falls into. The binding of the zinc ion is crucial for the protein to "
        "perform its catalytic function effectively, which involves the hydrolytic deamination of "
        "adenosine and 2'-deoxyadenosine, converting them into inosine and 2'-deoxyinosine, respectively. "
        "Without the zinc ion, the protein would likely be less efficient or unable to perform these "
        "biochemical transformations."
    ],
    [
        "The GO term encompassing ATP hydrolysis activity involves molecular function for this protein. "
        "Part of the ABC transporter complex PstSACB involved in phosphate import In charge of facilitating "
        "the energy coupling required for the transport system. Lactobacillales encompasses the source "
        "organism of this protein in the taxonomic hierarchy. The protein sequence derives from the organism "
        "named Streptococcus agalactiae serotype III (strain NEM316). gbs1950 is the Ordered Locus Name "
        "assigned to the gene associated with this protein. plasma membrane is encompassed by the GO term "
        "associated with this protein regarding cellular component. The GO term of this protein covers "
        "ATPase-coupled phosphate ion transmembrane transporter activity with respect to molecular function. "
        "In regards to molecular function, the GO term associated with this protein integrates inorganic "
        "phosphate transmembrane transporter activity. The specific location of this protein can be found at "
        "Cell membrane. The complex is composed of two ATP-binding proteins (PstB), two transmembrane "
        "proteins (PstC and PstA) and a solute-binding protein (PstS)."
    ],
]

INPUT_INFO = (
    "Pinal accepts keywords, short sentences, and long sentences as input. "
    "<a href='https://chatgpt.com/'>ChatGPT</a>, "
    "<a href='https://llama3.replicate.dev/'>Llama</a>, and other "
    "<a href='https://poe.com/'>LLMs</a> are recommended to optimize the description."
)

# ---------------------------------------------------------------------------
# In-process task queue (shared by all browser sessions of this frontend)
# ---------------------------------------------------------------------------

_LOCK = threading.RLock()
_COND = threading.Condition(_LOCK)
_TASKS: Dict[str, Dict[str, Any]] = {}
_JOBS: Dict[str, Dict[str, Any]] = {}
_WAITING: "deque[str]" = deque()
_WORKERS_STARTED = False
_TASK_SEQ = 0
_REVISION = 0
_CLEAR_MAP: Dict[str, str] = {}

_DOWNLOAD_LOCK = threading.Lock()
_DOWNLOAD_CACHE: Dict[str, Any] = {"revision": -1, "path": None}

STATUS_TEXT = {
    "queued": "排队中",
    "running": "运行中",
    "done": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
}

QUEUE_HEADERS = [
    "任务名",
    "轮次",
    "状态",
    "排队位置",
    "Worker",
    "耗时(s)",
    "序列数",
    "错误",
]
QUEUE_DATATYPE = ["str"] * len(QUEUE_HEADERS)


def _max_concurrent() -> int:
    try:
        value = int(getattr(config, "PINAL_FRONTEND_DISPATCH_CONCURRENCY", 8))
    except Exception:  # noqa: BLE001
        value = 8
    return max(1, value)


def _fmt_time(ts: Optional[float]) -> str:
    if not ts:
        return "-"
    return time.strftime("%H:%M:%S", time.localtime(ts))


def _elapsed(job: Dict[str, Any]) -> str:
    started = job.get("started")
    if not started:
        return ""
    end = job.get("finished") or time.time()
    return f"{max(0.0, end - started):.1f}"


def _worker_loop() -> None:
    while True:
        with _COND:
            while not _WAITING:
                _COND.wait()
            job_id = _WAITING.popleft()
            job = _JOBS.get(job_id)
            if job is None or job.get("status") == "cancelled":
                continue
            job["status"] = "running"
            job["started"] = time.time()
            user_input = job["input"]
            designed_num = int(job["designed_num"])
        _execute_job(job_id, user_input, designed_num)


def _ensure_workers_locked() -> None:
    """Start the fixed worker pool lazily (caller must hold _COND/_LOCK)."""
    global _WORKERS_STARTED
    if _WORKERS_STARTED:
        return
    _WORKERS_STARTED = True
    for idx in range(_max_concurrent()):
        thread = threading.Thread(
            target=_worker_loop,
            name=f"pinal-queue-{idx}",
            daemon=True,
        )
        thread.start()


def _execute_job(job_id: str, user_input: str, designed_num: int) -> None:
    global _REVISION
    try:
        response = requests.get(
            f"{config.PINAL_MANAGER_URL}/design",
            params={"input": user_input, "designed_num": designed_num},
            timeout=(30, config.PINAL_FRONTEND_REQUEST_TIMEOUT),
        )
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise RuntimeError(str(data["error"]))
        file_path = data.get("file_path")
        if not file_path:
            raise RuntimeError("manager returned no result file")
        with open(file_path, "r", encoding="utf-8") as fh:
            records = json.load(fh)
        if not isinstance(records, list):
            raise RuntimeError("unexpected result payload")

        rows: List[Dict[str, Any]] = []
        for item in records:
            if not isinstance(item, dict) or "sequence" not in item:
                continue
            sequence = item["sequence"]
            if not sequence:
                continue
            structure = item.get("structure", "")
            logp_per_token = (
                item["sequence_logp"] + item["structure_logp"]
            ) / len(sequence)
            protrek_val = item.get("protrek_score")
            rows.append(
                {
                    "Log(p) Per Token": round(float(logp_per_token), 4),
                    "Protrek Score": "N/A" if protrek_val is None else protrek_val,
                    "Protein Sequence": sequence,
                    "Foldseek 3Di Sequence": strip_structure_tokens(structure),
                }
            )
        if not rows:
            raise RuntimeError("no valid protein sequences were generated")

        with _LOCK:
            job = _JOBS.get(job_id)
            if job is not None:
                job["status"] = "done"
                job["worker"] = data.get("worker")
                job["rows"] = rows
                job["seq_count"] = len(rows)
                job["finished"] = time.time()
                job["error"] = None
                _REVISION += 1
    except Exception as exc:  # noqa: BLE001
        with _LOCK:
            job = _JOBS.get(job_id)
            if job is not None:
                job["status"] = "failed"
                job["error"] = str(exc)[:400]
                job["finished"] = time.time()
                _REVISION += 1
    finally:
        with _COND:
            _COND.notify_all()


def _auto_task_name_locked() -> str:
    global _TASK_SEQ
    existing = {task["name"] for task in _TASKS.values()}
    while True:
        _TASK_SEQ += 1
        candidate = f"task-{_TASK_SEQ}"
        if candidate not in existing:
            return candidate


def load_example(example):
    return example[0]


def submit_task(
    task_name: str,
    user_input: str,
    designed_num: int,
    repeats: int,
):
    text = (user_input or "").strip()
    if not text:
        raise gr.Error("请先输入目标蛋白的描述。")
    global _REVISION
    designed_num = int(designed_num)
    repeats = max(1, int(repeats))

    with _COND:
        _ensure_workers_locked()
        name = (task_name or "").strip() or _auto_task_name_locked()
        task_id = uuid.uuid4().hex[:10]
        now = time.time()
        job_ids = []
        for repeat_index in range(1, repeats + 1):
            job_id = uuid.uuid4().hex[:12]
            _JOBS[job_id] = {
                "job_id": job_id,
                "task_id": task_id,
                "task_name": name,
                "repeat_index": repeat_index,
                "input": text,
                "designed_num": designed_num,
                "status": "queued",
                "created": now,
                "started": None,
                "finished": None,
                "worker": None,
                "error": None,
                "rows": None,
                "seq_count": 0,
            }
            job_ids.append(job_id)
            _WAITING.append(job_id)
        _TASKS[task_id] = {
            "task_id": task_id,
            "name": name,
            "input": text,
            "designed_num": designed_num,
            "repeats": repeats,
            "created": now,
            "job_ids": job_ids,
        }
        _REVISION += 1
        _COND.notify_all()

    outputs = refresh_all()
    return (*outputs, "")


def _remove_task_locked(task_id: str) -> None:
    task = _TASKS.pop(task_id, None)
    if not task:
        return
    for job_id in task["job_ids"]:
        try:
            _WAITING.remove(job_id)
        except ValueError:
            pass
        _JOBS.pop(job_id, None)
        # Running jobs keep executing in the background thread; when they
        # finish, updates are ignored because the job is no longer stored.


def clear_selected(selected_label: Optional[str]):
    global _REVISION
    with _COND:
        task_id = _CLEAR_MAP.get(selected_label or "")
        if task_id:
            _remove_task_locked(task_id)
            _REVISION += 1
            _COND.notify_all()
    return refresh_all()


def clear_all():
    global _REVISION
    with _COND:
        _TASKS.clear()
        _JOBS.clear()
        _WAITING.clear()
        _CLEAR_MAP.clear()
        _REVISION += 1
        _COND.notify_all()
    return refresh_all()


def _snapshot():
    with _LOCK:
        waiting = list(_WAITING)
        waiting_pos = {job_id: idx + 1 for idx, job_id in enumerate(waiting)}
        status_counts = {"queued": 0, "running": 0, "done": 0, "failed": 0}
        queue_rows = []
        tasks = list(_TASKS.values())
        task_choices: List[str] = []
        clear_map: Dict[str, str] = {}

        for task in tasks:
            counts = {"queued": 0, "running": 0, "done": 0, "failed": 0}
            for job_id in task["job_ids"]:
                job = _JOBS.get(job_id)
                if job is None or job["status"] == "cancelled":
                    continue
                status = job["status"]
                if status in counts:
                    counts[status] += 1
                    status_counts[status] += 1
                position = waiting_pos.get(job_id, "")
                queue_rows.append(
                    [
                        task["name"],
                        str(job["repeat_index"]),
                        STATUS_TEXT.get(status, status),
                        str(position) if position != "" else "",
                        job.get("worker") or "",
                        _elapsed(job),
                        str(job.get("seq_count") or ""),
                        (job.get("error") or "")[:200],
                    ]
                )
            summary = (
                f"排队{counts['queued']} · 运行{counts['running']} · "
                f"完成{counts['done']}"
            )
            if counts["failed"]:
                summary += f" · 失败{counts['failed']}"
            label = f"{task['name']}  [{summary}]  #{task['task_id'][:4]}"
            task_choices.append(label)
            clear_map[label] = task["task_id"]

        _CLEAR_MAP.clear()
        _CLEAR_MAP.update(clear_map)
    return queue_rows, status_counts, task_choices, tasks


def _stats_markdown(status_counts: Dict[str, int]) -> str:
    lines = [
        f"**前端队列**：排队 **{status_counts['queued']}** · "
        f"运行 **{status_counts['running']}** · "
        f"已完成 **{status_counts['done']}** · "
        f"失败 **{status_counts['failed']}** "
        f"（并发上限 {_max_concurrent()}）"
    ]
    try:
        response = requests.get(
            f"{config.PINAL_MANAGER_URL}/workers", timeout=1.0
        )
        response.raise_for_status()
        counts = response.json().get("counts", {})
        lines.append(
            f"**Worker 池**：总数 {counts.get('total', '?')} · "
            f"健康 {counts.get('healthy', '?')} · "
            f"空闲 {counts.get('idle', '?')} · "
            f"忙碌 {counts.get('busy', '?')}"
        )
    except Exception:  # noqa: BLE001
        lines.append("**Worker 池**：manager 状态暂不可用")
    return "\n\n".join(lines)


def _render_results(tasks: List[Dict[str, Any]]) -> str:
    with _LOCK:
        rendered = []
        for task in tasks:
            jobs = []
            for job_id in task["job_ids"]:
                job = _JOBS.get(job_id)
                if job is None or job["status"] == "cancelled":
                    continue
                jobs.append(
                    {
                        "repeat_index": job["repeat_index"],
                        "status": job["status"],
                        "worker": job.get("worker"),
                        "error": job.get("error"),
                        "rows": job.get("rows"),
                        "elapsed": _elapsed(job),
                    }
                )
            rendered.append((dict(task), jobs))

    if not rendered:
        return "_暂无任务。提交任务后会在这里按任务名分组展示结果。_"

    parts = []
    any_rows = False
    for task, jobs in rendered:
        lines = [f"### 🧾 {task['name']}"]
        description = task["input"]
        if len(description) > 180:
            description = description[:180] + "…"
        lines.append(
            f"描述：{description} ｜ 每次数量：{task['designed_num']} ｜ "
            f"重复次数：{task['repeats']} ｜ 提交时间：{_fmt_time(task['created'])}"
        )
        for job in jobs:
            status = job["status"]
            status_label = STATUS_TEXT.get(status, status)
            header = f"#### 第 {job['repeat_index']} 轮 · {status_label}"
            if job.get("worker"):
                header += f" · {job['worker']}"
            if job.get("elapsed"):
                header += f" · {job['elapsed']}s"
            lines.append(header)

            if status == "done" and job["rows"]:
                any_rows = True
                df = pd.DataFrame(
                    [
                        {
                            "#": idx + 1,
                            "Log(p) Per Token": row["Log(p) Per Token"],
                            "Protrek Score": row["Protrek Score"],
                            "Protein Sequence": row["Protein Sequence"],
                        }
                        for idx, row in enumerate(job["rows"])
                    ]
                )
                lines.append(df.to_markdown(index=False))
            elif status == "failed":
                lines.append(f"```\n{job.get('error') or '未知错误'}\n```")
            elif status == "running":
                lines.append("_推理中，完成后自动显示结果…_")
            else:
                lines.append("_排队中，等待空闲 worker…_")
        parts.append("\n\n".join(lines))

    markdown = "\n\n---\n\n".join(parts)
    if any_rows:
        markdown += "\n\n" + PINAL_ANNOTATIONS
    return markdown


def _write_all_results_tsv() -> Optional[str]:
    rows: List[Dict[str, Any]] = []
    with _LOCK:
        for task in _TASKS.values():
            for job_id in task["job_ids"]:
                job = _JOBS.get(job_id)
                if not job or job["status"] != "done" or not job.get("rows"):
                    continue
                for idx, row in enumerate(job["rows"]):
                    rows.append(
                        {
                            "Task": task["name"],
                            "Repeat": job["repeat_index"],
                            "Index": idx + 1,
                            "Log(p) Per Token": row["Log(p) Per Token"],
                            "Protrek Score": row["Protrek Score"],
                            "Protein Sequence": row["Protein Sequence"],
                            "Foldseek 3Di Sequence": row["Foldseek 3Di Sequence"],
                        }
                    )
    if not rows:
        return None
    return write_tsv_temp(rows, prefix="pinal_tasks_")


def refresh_all(selected_label: Optional[str] = None):
    queue_rows, status_counts, task_choices, tasks = _snapshot()
    stats_md = _stats_markdown(status_counts)
    results_md = _render_results(tasks)

    with _LOCK:
        revision = _REVISION
    with _DOWNLOAD_LOCK:
        if _DOWNLOAD_CACHE["revision"] != revision:
            tsv_path = _write_all_results_tsv()
            _DOWNLOAD_CACHE["revision"] = revision
            _DOWNLOAD_CACHE["path"] = tsv_path
        tsv_path = _DOWNLOAD_CACHE["path"]

    if selected_label in task_choices:
        dropdown_update = gr.update(choices=task_choices, value=selected_label)
    else:
        dropdown_update = gr.update(choices=task_choices, value=None)

    if tsv_path:
        download_update = gr.update(value=tsv_path, visible=True)
    else:
        download_update = gr.update(visible=False)

    return stats_md, queue_rows, dropdown_update, results_md, download_update


def build_pinal_ui() -> None:
    if config.CONTACT_EMAILS:
        gr.Markdown(
            f"### <span style='color: red;'>If you have any questions, feel free to contact {config.CONTACT_EMAILS}.</span>"
        )
    gr.Markdown("# Programmable protein design from natural language")
    gr.Markdown(
        "# >>> Read [FAQs](https://github.com/westlake-repl/Denovo-Pinal/wiki/FAQs)"
    )

    notes = [
        "*Note 1: The online server uses 15.5B T2struct and 760M SaProt-T to design proteins. "
        "For other versions of Pinal, please refer to [GitHub](https://github.com/westlake-repl/Denovo-Pinal).*",
        "*Note 2: The online server has restrictions on protein length (maximum 1024 amino acids) "
        "and does not support viral protein design for security considerations.*",
    ]
    if config.SAPROT_DEMO_URL:
        notes.append(
            "*Note 3: If you want to further edit the protein designed by Pinal, or design a protein "
            f"based on a partial protein sequence and structure, please visit [SaProt-T]({config.SAPROT_DEMO_URL}).*"
        )
    gr.Markdown("\n> \n".join(f"> {note}" for note in notes))

    gr.Markdown(
        "> **任务队列说明**：填写任务名、描述和重复次数后点击「提交任务到队列」。"
        "可以连续提交多个任务或同一任务的多次设计，前端按并发上限自动排队；"
        "任务表和结果区会按任务队列名称展示进度与结果。"
        "「清除选中任务」用于清除单条任务，「清除全部」清空面板（运行中的底层请求仍会跑完）。"
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            task_name = gr.Textbox(
                label="任务名称（队列中显示）",
                placeholder="留空自动生成，例如 task-1",
                lines=1,
            )
            input_box = gr.Textbox(
                label="Input: the description of the desired protein.",
                lines=5,
                info=INPUT_INFO,
            )
            with gr.Row():
                designed_num = gr.Slider(
                    minimum=5,
                    maximum=30,
                    value=5,
                    step=5,
                    label="The number of proteins",
                )
                repeats = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=1,
                    step=1,
                    label="重复次数（同一描述的并发批次）",
                )
            examples = gr.Dataset(
                samples=SAMPLES, components=[input_box], label="Input examples"
            )
            examples.click(fn=load_example, inputs=[examples], outputs=input_box)
            submit_btn = gr.Button(value="🚀 提交任务到队列", variant="primary")

        with gr.Column(scale=2):
            stats_md = gr.Markdown("**前端队列**：等待提交任务。")
            queue_table = gr.Dataframe(
                headers=QUEUE_HEADERS,
                datatype=QUEUE_DATATYPE,
                value=[],
                interactive=False,
                wrap=True,
                label="任务队列（排队 / 运行 / 完成）",
            )
            with gr.Row():
                clear_dd = gr.Dropdown(
                    label="选择要清除的任务",
                    choices=[],
                    value=None,
                    scale=3,
                )
                clear_one_btn = gr.Button(
                    value="🧹 清除选中任务", scale=1
                )
                clear_all_btn = gr.Button(value="🗑️ 清除全部", scale=1)
            download_btn = gr.DownloadButton(
                label="⬇️ 下载全部结果 (TSV)", visible=False
            )

    gr.Markdown("## 设计结果（按任务队列名称分组）")
    results = gr.Markdown(label="results")

    timer = gr.Timer(2.0)
    timer.tick(
        fn=refresh_all,
        inputs=[clear_dd],
        outputs=[
            stats_md,
            queue_table,
            clear_dd,
            results,
            download_btn,
        ],
        show_progress="hidden",
    )

    submit_btn.click(
        fn=submit_task,
        inputs=[task_name, input_box, designed_num, repeats],
        outputs=[
            stats_md,
            queue_table,
            clear_dd,
            results,
            download_btn,
            task_name,
        ],
        concurrency_limit=config.PINAL_FRONTEND_CONCURRENCY,
    )
    clear_one_btn.click(
        fn=clear_selected,
        inputs=[clear_dd],
        outputs=[
            stats_md,
            queue_table,
            clear_dd,
            results,
            download_btn,
        ],
    )
    clear_all_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[
            stats_md,
            queue_table,
            clear_dd,
            results,
            download_btn,
        ],
    )

    if config.ICP_RECORD:
        gr.HTML(
            f"""
            <div style="
                text-align: center;
                margin-top: 40px;
                padding: 18px 0;
                color: #666;
                font-size: 14px;
                border-top: 1px solid #eee;
            ">
                <a href="https://beian.miit.gov.cn/"
                   target="_blank"
                   rel="noopener noreferrer"
                   style="color: #666; text-decoration: none;">
                    {config.ICP_RECORD}
                </a>
            </div>
            """
        )


def create_demo() -> gr.Blocks:
    with gr.Blocks(title="Pinal (从头设计蛋白质)") as demo:
        build_pinal_ui()
    return demo


if __name__ == "__main__":
    demo = create_demo()
    demo.launch(
        server_name=config.PINAL_FRONTEND_HOST,
        server_port=config.PINAL_FRONTEND_PORT,
    )
