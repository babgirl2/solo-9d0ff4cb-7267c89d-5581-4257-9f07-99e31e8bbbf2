"""固定批容量的连续组批（continuous batching）调度引擎。

规则：
- 批容量固定为 ``capacity``。请求在遇到 EOS、达到词元上限或被取消后，
  于下一轮从批中移除，排队请求立即补位。
- 每个请求持有独立的 ``np.random.Generator(seed)``；每轮对整批做一次
  ``TinyRNN.batch_forward``，再逐请求用各自的 RNG 抽样。RNG 只按该请求
  自己的生成轮次推进，与同批其他请求无关，因此独跑与混合组批等价。
- 取消由后台线程外的调用方提交；引擎在每轮边界统一受理，一旦受理，
  状态终态为 cancelled，不可能再变成 completed。
- **原子发布**：前向与抽样在锁外完成后，本轮“采纳的词元、状态、停止原因、
  轮次记录、补位”在同一临界区内一次性生效。对外查询只返回该临界区内
  构造的不可变快照，因此客户端不会先看到某个词元、随后又被撤回，也不会
  看到 ``n_generated`` 与词元列表对不上。本轮结果生效前受理的取消会丢弃
  本轮候选词元，只保留此前已生成的词元；同批其他请求照常推进。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .model import EOS_ID, TinyRNN, encode_prompt

# 请求状态机
QUEUED = "queued"
RUNNING = "running"
COMPLETED = "completed"  # 终态：遇到 EOS 或达到 max_tokens
CANCELLED = "cancelled"  # 终态：取消已受理
FAILED = "failed"        # 终态


@dataclass
class Request:
    id: str
    prompt: str
    seed: int
    max_tokens: int
    status: str = QUEUED
    # 运行期
    rng: np.random.Generator | None = None
    hidden: np.ndarray | None = None
    next_input: int | None = None
    generated: list[int] = field(default_factory=list)
    stop_reason: str | None = None  # eos / max_tokens / cancelled
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_round: int | None = None  # 首个实际运行的引擎轮次
    last_round: int | None = None     # 最近一次生效的轮次（词元采纳/取消/结束）

    @property
    def n_generated(self) -> int:
        return len(self.generated)


@dataclass(frozen=True)
class RoundRecord:
    """一轮组批的不可变记录。

    ``sampled`` 是本轮为每个在批请求抽样得到的候选词元；``adopted`` 标明该
    候选是否真正追加进请求结果（取消在本轮结果生效前被受理时为 False）。
    记录在引擎锁内与请求状态、词元列表同一临界区发布，因此 ``/rounds``
    不会看到“半轮”状态。
    """

    round: int
    request_ids: list[str]
    sampled: dict[str, int]
    adopted: dict[str, bool]
    finished: dict[str, str]  # request_id -> stop_reason
    admitted: list[str]
    batch_size: int


@dataclass(frozen=True)
class RequestSnapshot:
    """请求在某一时刻的一致快照（字段均出自同一把锁内）。

    ``n_generated`` 由 ``generated`` 推导，二者不可能对不上。
    """

    id: str
    prompt: str
    seed: int
    max_tokens: int
    status: str
    stop_reason: str | None
    generated: list[int]
    generated_tokens: list[str]
    started_round: int | None
    last_round: int | None
    error: str | None

    @property
    def n_generated(self) -> int:
        return len(self.generated)


class BatchEngine:
    def __init__(
        self,
        model: TinyRNN,
        capacity: int = 4,
        poll_interval: float = 0.02,
        round_interval: float = 0.0,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.model = model
        self.capacity = capacity
        self.poll_interval = poll_interval
        # 每轮结束后的可选节拍，便于观察/测试中途取消；默认 0 不拖慢服务
        self.round_interval = round_interval

        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._requests: dict[str, Request] = {}
        self._queue: deque[str] = deque()
        self._active: list[str] = []
        self._cancel: set[str] = set()
        self._round = 0
        self._round_log: deque[RoundRecord] = deque(maxlen=1000)
        self._thread: threading.Thread | None = None
        self._stopping = False

    # ---------- 生命周期 ----------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run_loop, name="batch-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    # ---------- 对外操作（FastAPI 线程调用） ----------

    def submit(self, req: Request) -> None:
        with self._cv:
            if req.id in self._requests:
                raise ValueError(f"duplicate request id: {req.id}")
            self.model.register_prompt(req.prompt)
            prompt_ids = encode_prompt(req.prompt)
            # 预填在提交线程完成；纯确定性计算，与组批无关
            hidden, last = self.model.prefill(prompt_ids)
            req.rng = np.random.default_rng(req.seed)
            req.hidden = hidden
            req.next_input = last
            self._requests[req.id] = req
            self._queue.append(req.id)
            self._cv.notify_all()

    def request_cancel(self, request_id: str) -> bool:
        """提交取消请求。返回 True 表示本次调用受理了取消。

        已处于终态（completed/cancelled/failed）的请求无法再取消。
        排队中的请求立即生效（不产生任何词元、不进批）；在批请求的取消
        记录到下一轮边界，在本轮结果发布时统一生效。
        """
        with self._cv:
            req = self._requests.get(request_id)
            if req is None or req.status in (COMPLETED, CANCELLED, FAILED):
                return False
            if req.status == QUEUED:
                # 排队中：立即终态并移出队列，客户端无需等到队首
                try:
                    self._queue.remove(request_id)
                except ValueError:
                    pass
                req.status = CANCELLED
                req.stop_reason = "cancelled"
                self._cv.notify_all()
                return True
            self._cancel.add(request_id)
            self._cv.notify_all()
            return True

    def get(self, request_id: str) -> RequestSnapshot | None:
        """返回请求的一致快照；未找到时为 None。

        状态、停止原因、词元列表在同一临界区内复制，调用方永远不会观察到
        引擎线程“抽样后、发布前”的中间态。
        """
        with self._lock:
            req = self._requests.get(request_id)
            if req is None:
                return None
            return self._snapshot_locked(req)

    def snapshot_ids(self) -> list[str]:
        with self._lock:
            return list(self._requests.keys())

    def list_snapshots(self) -> list[RequestSnapshot]:
        """按提交顺序返回全部请求的一致快照（同一锁内一次性复制）。"""
        with self._lock:
            return [self._snapshot_locked(req) for req in self._requests.values()]

    def _snapshot_locked(self, req: Request) -> RequestSnapshot:
        """在锁内把请求复制成不可变快照（解码也只读模型注册表）。"""
        token_ids = list(req.generated)
        return RequestSnapshot(
            id=req.id,
            prompt=req.prompt,
            seed=req.seed,
            max_tokens=req.max_tokens,
            status=req.status,
            stop_reason=req.stop_reason,
            generated=token_ids,
            generated_tokens=[self.model.decode(t) for t in token_ids],
            started_round=req.started_round,
            last_round=req.last_round,
            error=req.error,
        )

    def recent_rounds(self, limit: int = 20) -> list[RoundRecord]:
        with self._lock:
            if limit <= 0:
                return list(self._round_log)
            return list(self._round_log)[-limit:]

    def reset_round_log(self) -> None:
        with self._lock:
            self._round_log.clear()

    def wait_terminal(self, request_id: str, timeout: float | None = None) -> RequestSnapshot | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while True:
                req = self._requests.get(request_id)
                if req is not None and req.status in (COMPLETED, CANCELLED, FAILED):
                    return self._snapshot_locked(req)
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                if remaining == 0.0:
                    return None if req is None else self._snapshot_locked(req)
                self._cv.wait(timeout=remaining)

    def wait_cancel_applied(self, request_id: str, timeout: float | None = None) -> RequestSnapshot | None:
        """等待已受理的取消生效，返回生效后的快照。

        受理语义：
        - 排队中提交取消：立即生效，返回即可；
        - 在批提交取消：等待本轮结果发布时统一生效（``_cancel`` 被消费）。
        超时仍未生效时返回当前快照，调用方可据 ``status`` 判断。
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            while True:
                req = self._requests.get(request_id)
                if req is None:
                    return None
                if req.status in (COMPLETED, CANCELLED, FAILED) or request_id not in self._cancel:
                    return self._snapshot_locked(req)
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                if remaining == 0.0:
                    return self._snapshot_locked(req)
                self._cv.wait(timeout=remaining)

    # ---------- 引擎主循环（单后台线程） ----------

    def _run_loop(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._active and not self._stopping:
                    self._cv.wait(timeout=self.poll_interval)
                if self._stopping and not self._active and not self._queue:
                    return
                self._admit_locked()
                active_ids = list(self._active)

            if not active_ids:
                continue

            try:
                self._run_round(active_ids)
            except Exception as exc:  # 防御：单轮异常不应杀死引擎线程
                with self._cv:
                    for rid in active_ids:
                        req = self._requests[rid]
                        if req.status not in (COMPLETED, CANCELLED, FAILED):
                            req.status = FAILED
                            req.error = repr(exc)
                    # 这些请求已不再运行，清理未消费的取消标记
                    self._cancel.difference_update(active_ids)
                    self._active = []
                    self._cv.notify_all()

    def _admit_locked(self) -> list[str]:
        """用排队请求把批补到固定容量，返回本轮新准入的请求 id。

        排队请求的取消在 ``request_cancel`` 中已立即生效并移出队列，
        因此这里准入的请求必定仍为 queued。
        """
        admitted: list[str] = []
        while len(self._active) < self.capacity and self._queue:
            rid = self._queue.popleft()
            req = self._requests[rid]
            if req.status != QUEUED:  # 防御：已被即时取消
                continue
            req.status = RUNNING
            req.started_round = self._round + 1  # 下一轮才首次执行
            self._active.append(rid)
            admitted.append(rid)
        return admitted

    def _run_round(self, active_ids: list[str]) -> None:
        # ---- 阶段一：锁外取输入（只读副本）----
        with self._lock:
            reqs = [self._requests[rid] for rid in active_ids]
            token_in = np.asarray([r.next_input for r in reqs], dtype=np.int64)
            hidden_in = np.vstack([r.hidden for r in reqs])

        # 每轮全批仅一次 CPU 批量前向。
        # 批量前向期间不持锁：查询与取消提交都可以正常进行。
        hidden_out, logits = self.model.batch_forward(token_in, hidden_in)
        probs = self.model.softmax(logits)

        sampled: dict[str, int] = {}
        proposed_hidden: dict[str, np.ndarray] = {}
        for i, req in enumerate(reqs):
            # 各请求独立 RNG，仅按自身生成轮次消费随机数。
            # RNG 仅在引擎线程使用，前向期间无并发消费者。
            token_id = int(req.rng.choice(len(probs[i]), p=probs[i]))
            sampled[req.id] = token_id
            proposed_hidden[req.id] = hidden_out[i]

        # ---- 阶段二：锁内一次性发布本轮结果 ----
        # 词元、隐状态、状态/停止原因、轮次记录与补位同临界区生效；
        # 对外快照只在此临界区内复制，因此不存在“先见词元后撤回”。
        with self._cv:
            self._round += 1
            round_no = self._round

            adopted: dict[str, bool] = {}
            finished: dict[str, str] = {}
            for req in reqs:
                token_id = sampled[req.id]
                req.last_round = round_no
                if req.id in self._cancel:
                    # 本轮结果生效前已受理取消：丢弃候选词元，保留此前结果
                    req.status = CANCELLED
                    req.stop_reason = "cancelled"
                    adopted[req.id] = False
                    finished[req.id] = "cancelled"
                    continue

                req.hidden = proposed_hidden[req.id]
                req.generated.append(token_id)
                req.next_input = token_id
                adopted[req.id] = True
                if token_id == EOS_ID:
                    req.status = COMPLETED
                    req.stop_reason = "eos"
                    finished[req.id] = "eos"
                elif req.n_generated >= req.max_tokens:
                    req.status = COMPLETED
                    req.stop_reason = "max_tokens"
                    finished[req.id] = "max_tokens"

            self._cancel.difference_update(finished.keys())
            survivors = [rid for rid in active_ids if rid not in finished]
            self._active = survivors
            # 下一轮立即补位（记录补位发生在哪一轮）
            admitted = self._admit_locked()

            self._round_log.append(
                RoundRecord(
                    round=round_no,
                    request_ids=list(active_ids),
                    sampled=sampled,
                    adopted=adopted,
                    finished=finished,
                    admitted=admitted,
                    batch_size=len(active_ids),
                )
            )
            self._cv.notify_all()
        if self.round_interval:
            time.sleep(self.round_interval)
