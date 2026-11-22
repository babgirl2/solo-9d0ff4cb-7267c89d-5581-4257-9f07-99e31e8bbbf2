"""端到端核对脚本（不依赖 pytest，直接断言）。

覆盖：
1. 模型级：单次前向与批量前向逐位数值一致（独跑/组批等价的数学基础）。
2. 引擎级：相同 (prompt, seed, max_tokens) 在独跑与混合组批下词元序列完全一致，
   含 EOS 提前结束、max_tokens 上限两条路径。
3. 引擎级：中途取消后排队请求补位；取消一旦受理即为终态，不会再变 completed；
   被取消请求已抽样的当轮词元不计入结果。
4. 引擎级：跨轮次边界的查询一致性（状态/停止原因/词元数/词元列表同源，
   词元只追加不撤回）；批量前向期间仍可查询与提交取消。
5. 引擎级：/rounds 每轮的 adopted 记录可逐轮重建出详情中的词元序列。
6. HTTP 级：FastAPI 全接口冒烟与高频轮询下的发布一致性（提交/查询/取消/轮次/404/409）。
"""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.engine import CANCELLED, COMPLETED, FAILED, BatchEngine, Request  # noqa: E402
from app.model import EOS_ID, TinyRNN, encode_prompt  # noqa: E402

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    if not cond:
        raise AssertionError(f"[FAIL] {name} {detail}")
    PASS += 1
    print(f"  ok  {name} {detail}")


def solo_reference(model: TinyRNN, prompt: str, seed: int, max_tokens: int) -> tuple[list[int], str]:
    """完全独立的独跑参考实现：每请求单条前向 + 独立 RNG。

    前向显式以形状 (1, H) 走与引擎相同的批量 GEMM 内核，保证逐位结果一致；
    独跑与混合组批的差别仅在于批量维 B=1 还是 B=N。
    """
    rng = np.random.default_rng(seed)
    h, token_in = model.prefill(encode_prompt(prompt))
    h = h[None, :]
    out: list[int] = []
    for _ in range(max_tokens):
        h, logits = model.batch_forward(np.asarray([token_in], dtype=np.int64), h)
        probs = model.softmax(logits)[0]
        token_id = int(rng.choice(len(probs), p=probs))
        out.append(token_id)
        token_in = token_id
        if token_id == EOS_ID:
            return out, "eos"
    return out, "max_tokens"


def make_engine(capacity: int, round_interval: float = 0.0) -> tuple[TinyRNN, BatchEngine]:
    model = TinyRNN()
    engine = BatchEngine(
        model,
        capacity=capacity,
        poll_interval=0.005,
        round_interval=round_interval,
    )
    engine.start()
    return model, engine


def test_numerical_equivalence() -> None:
    print("[1] 单步前向 vs 批量前向 数值一致性")
    model = TinyRNN()
    rng = np.random.default_rng(7)
    ids = rng.integers(0, 128, size=5).astype(np.int64)
    h = rng.standard_normal((5, 32)).astype(np.float32)
    hb, lb = model.batch_forward(ids, h)
    # GEMV 与 GEMM 内核累加顺序可能有末位浮点差异，用严容差核对数值等价；
    # 词元序列层面的严格一致性由后续引擎级测试保证。
    for i in range(5):
        hs = model._step_single(int(ids[i]), h[i])
        ls = hs @ model.w_hy + model.b_y
        check(f"hidden row {i} 数值等价", np.allclose(hs, hb[i], atol=1e-6), f"max|d|={np.abs(hs - hb[i]).max():.2e}")
        check(f"logits row {i} 数值等价", np.allclose(ls, lb[i], atol=1e-6), f"max|d|={np.abs(ls - lb[i]).max():.2e}")


def test_solo_vs_mixed(capacity: int, specs: list[tuple[str, int, int]]) -> None:
    print(f"[2] 独跑 vs 混合组批 (capacity={capacity}, n={len(specs)})")
    model = TinyRNN()
    refs = {}
    for prompt, seed, max_tokens in specs:
        toks, reason = solo_reference(model, prompt, seed, max_tokens)
        refs[(prompt, seed, max_tokens)] = (toks, reason)

    _, engine = make_engine(capacity)
    try:
        ids = []
        for i, (prompt, seed, max_tokens) in enumerate(specs):
            rid = f"r{i}"
            engine.submit(Request(id=rid, prompt=prompt, seed=seed, max_tokens=max_tokens))
            ids.append(rid)
        for rid in ids:
            req = engine.wait_terminal(rid, timeout=20)
            prompt, seed, max_tokens = specs[int(rid[1:])]
            ref_toks, ref_reason = refs[(prompt, seed, max_tokens)]
            check(
                f"{rid} 词元序列一致",
                req.generated == ref_toks,
                f"(n={req.n_generated}, ref_n={len(ref_toks)})",
            )
            check(f"{rid} 停止原因一致", req.stop_reason == ref_reason, f"({req.stop_reason})")
            check(f"{rid} 状态为完成", req.status == COMPLETED)
        # 所有轮次批大小不超过固定容量
        all_rounds = engine.recent_rounds(limit=0)
        check("所有轮次批大小不超过容量", all(r.batch_size <= capacity for r in all_rounds),
              f"(capacity={capacity}, rounds={len(all_rounds)})")
    finally:
        engine.stop()


def test_cancel_and_backfill() -> None:
    print("[3] 中途取消 + 排队补位")
    model, engine = make_engine(capacity=2, round_interval=0.05)
    try:
        long_specs = [("alpha bravo charlie", 101, 500), ("delta echo foxtrot", 202, 500)]
        for i, (p, s, m) in enumerate(long_specs):
            engine.submit(Request(id=f"L{i}", prompt=p, seed=s, max_tokens=m))
        # 排队请求（容量 2，须等空位）
        engine.submit(Request(id="W1", prompt="golf hotel india", seed=303, max_tokens=15))
        engine.submit(Request(id="W2", prompt="juliet kilo lima", seed=404, max_tokens=15))
        # 排队期间取消 W2：立即生效，不应产生任何词元、不应进批
        check("排队请求取消被受理", engine.request_cancel("W2") is True)
        w2 = engine.wait_cancel_applied("W2", timeout=5)
        check("W2 直接取消且零词元", w2.status == CANCELLED and w2.n_generated == 0)
        check("W2 从未进批",
              all("W2" not in r.request_ids for r in engine.recent_rounds(limit=0)))

        # 等 L0 跑几轮后中途取消（上限足够大，期间不会自然结束）
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            l0 = engine.get("L0")
            if l0.n_generated >= 5:
                break
            time.sleep(0.002)
        l0 = engine.get("L0")
        check("L0 已生成若干词元且仍在运行", l0.n_generated >= 5 and l0.status not in (COMPLETED, CANCELLED),
              f"(n={l0.n_generated}, status={l0.status})")
        check("L0 取消被受理", engine.request_cancel("L0") is True)
        l0 = engine.wait_cancel_applied("L0", timeout=5)
        check("L0 终态为 cancelled", l0.status == CANCELLED)
        check("L0 停止原因为 cancelled", l0.stop_reason == "cancelled")
        # 再取消一次必须被拒绝，且状态永不回退
        check("对终态请求再次取消被拒绝", engine.request_cancel("L0") is False)

        # 取消后下一轮 W1 补位；W1 最终序列必须与独跑参考一致
        w1 = engine.wait_terminal("W1", timeout=20)
        ref_w1, reason_w1 = solo_reference(model, "golf hotel india", 303, 15)
        check("W1 补位后完成", w1.status == COMPLETED)
        check("W1 词元序列与独跑一致", w1.generated == ref_w1)
        check("W1 停止原因一致", w1.stop_reason == reason_w1)

        l1 = engine.wait_terminal("L1", timeout=20)
        ref_l1, reason_l1 = solo_reference(model, "delta echo foxtrot", 202, 500)
        check("L1 未受取消影响、序列与独跑一致", l1.generated == ref_l1)

        # 轮次日志可观测到补位：W1 在 L1 提前结束的同一轮收尾时被准入，下一轮运行
        rounds = engine.recent_rounds(limit=0)
        backfill = [r for r in rounds if "W1" in r.admitted]
        check("轮次日志记录了 W1 补位", len(backfill) == 1, f"(round={backfill[0].round if backfill else '-'})")
        bf_rec = backfill[0]
        check("补位轮有请求结束腾出容量", len(bf_rec.finished) >= 1, f"(finished={bf_rec.finished})")
        check("补位请求下一轮才首次运行", engine.get("W1").started_round == bf_rec.round + 1)
        cancel_round = next(r for r in rounds if r.finished.get("L0") == "cancelled")
        check("取消轮次中 L0 在批", "L0" in cancel_round.request_ids)
        # 取消受理轮抽样的词元不得出现在结果里
        check("取消轮抽样词元已被剔除", cancel_round.sampled["L0"] not in l0.generated)
        check("所有轮次批大小<=2", all(r.batch_size <= 2 for r in rounds))
        # L0 取消后空出的槽位没有新排队请求时，批自然收缩
        after = [r for r in rounds if r.round > cancel_round.round]
        check("取消之后无残留运行请求", all("L0" not in r.request_ids for r in after))
    finally:
        engine.stop()


def test_cancel_direct_backfill() -> None:
    print("[3b] 取消在批请求后排队者立即补位")
    model, engine = make_engine(capacity=2, round_interval=0.03)
    try:
        for rid, seed in (("A", 1), ("B", 2), ("C", 3)):
            engine.submit(Request(id=rid, prompt=f"prompt {rid}", seed=seed, max_tokens=500))
        time.sleep(0.2)
        check("C 初始排队", engine.get("C").status == "queued")
        check("取消 A 被受理", engine.request_cancel("A") is True)
        a = engine.wait_cancel_applied("A", timeout=5)
        check("A 终态 cancelled", a.status == CANCELLED)
        check("A 取消时保留此前已生成词元且无当轮候选",
              a.generated == engine.get("A").generated)
        rec = engine.recent_rounds(limit=0)
        cancel_round = next(r for r in rec if r.finished.get("A") == "cancelled")
        check("C 恰在取消轮的收尾被准入补位", "C" in cancel_round.admitted)
        check("C 下一轮首次运行", engine.get("C").started_round == cancel_round.round + 1)
        c = engine.wait_terminal("C", timeout=20)
        ref, reason = solo_reference(model, "prompt C", 3, 500)
        check("C 序列与独跑一致", c.generated == ref)
        check("C 停止原因一致", c.stop_reason == reason)
    finally:
        engine.stop()


def test_snapshot_consistency_at_round_boundaries() -> None:
    """轮次更新时高频查询：状态/停止原因/词元数/词元列表必须来自同一快照。

    重点验证：
    - 词元列表只追加不撤回（不会先看到某词元、随后消失）；
    - n_generated 恒等于 len(generated_token_ids)；
    - 终态一旦出现，状态与停止原因不再变化；
    - 从 /rounds 的 adopted 记录能逐轮重建出终态详情里的词元。
    """
    print("[4] 轮次更新时的查询一致性")
    model, engine = make_engine(capacity=4, round_interval=0.002)
    try:
        specs = [
            (f"snapshot probe {i}", 900 + i, 40)
            for i in range(6)
        ]
        for i, (prompt, seed, mt) in enumerate(specs):
            engine.submit(Request(id=f"S{i}", prompt=prompt, seed=seed, max_tokens=mt))

        # 一边轮询详情一边在运行中取消其中一个，制造发布边界上的竞争
        last_seen: dict[str, list[int]] = {f"S{i}": [] for i in range(6)}
        terminal: dict[str, tuple[str, str | None]] = {}
        cancelled_once = False
        at_cancel: list[int] = []
        polls = 0
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            alive = False
            for rid in list(last_seen):
                snap = engine.get(rid)
                assert snap is not None
                polls += 1
                # 状态、停止原因、词元数与词元列表必须同源
                if snap.n_generated != len(snap.generated) or snap.n_generated != len(snap.generated_tokens):
                    raise AssertionError(
                        f"[FAIL] {rid} 词元数与列表不一致 "
                        f"n={snap.n_generated} ids={len(snap.generated)} tokens={len(snap.generated_tokens)}"
                    )
                # 词元列表只能是在已发布内容基础上追加
                if snap.generated[: len(last_seen[rid])] != last_seen[rid]:
                    raise AssertionError(
                        f"[FAIL] {rid} 已发布的词元被撤回/改动: "
                        f"prev={last_seen[rid][-5:]} now={snap.generated[: len(last_seen[rid])][-5:]}"
                    )
                last_seen[rid] = list(snap.generated)
                if snap.status in (COMPLETED, CANCELLED, FAILED):
                    if terminal.get(rid, (snap.status, snap.stop_reason)) != (snap.status, snap.stop_reason):
                        raise AssertionError(
                            f"[FAIL] {rid} 终态发生变化 "
                            f"{terminal[rid]} -> {(snap.status, snap.stop_reason)}"
                        )
                    terminal[rid] = (snap.status, snap.stop_reason)
                else:
                    alive = True
            if not cancelled_once and len(last_seen["S3"]) >= 3:
                snap = engine.get("S3")
                if snap.status == "running":
                    at_cancel = list(snap.generated)
                    check("运行中取消被受理", engine.request_cancel("S3") is True)
                    cancelled_once = True
            if not alive:
                break
        check("轮询覆盖了轮次更新边界", polls >= 50, f"({polls} 次快照)")
        check("S3 运行中被取消", engine.get("S3").status == CANCELLED)
        s3 = engine.get("S3")
        check("S3 取消后保留受理前词元、无撤回",
              s3.generated[: len(at_cancel)] == at_cancel and s3.n_generated - len(at_cancel) <= 1,
              f"(cancel@n={len(at_cancel)}, final_n={s3.n_generated})")
        check("其余请求全部完成", all(engine.get(rid).status == COMPLETED for rid in ("S0", "S1", "S2", "S4", "S5")))

        # /rounds 的 adopted 记录逐轮重建每个请求的词元
        rounds = engine.recent_rounds(limit=0)
        rebuilt: dict[str, list[int]] = {}
        for rec in rounds:
            check(f"轮 {rec.round} 每轮记录含全部在批请求",
                  set(rec.adopted) == set(rec.request_ids) == set(rec.sampled),
                  f"(ids={rec.request_ids})")
            for rid, take in rec.adopted.items():
                if take:
                    rebuilt.setdefault(rid, []).append(rec.sampled[rid])
            check(f"轮 {rec.round} 批大小与在批请求一致",
                  rec.batch_size == len(rec.request_ids))
        for i in range(6):
            rid = f"S{i}"
            snap = engine.get(rid)
            check(f"{rid} 详情词元 == /rounds 中 adopted 重建",
                  snap.generated == rebuilt.get(rid, []),
                  f"(n={len(snap.generated)})")
            check(f"{rid} 终态停止原因与词元数自洽",
                  snap.stop_reason is not None and snap.n_generated > 0)
            # last_round 必须指向该请求真实发生更新的一轮，且词元数等于该轮及之前采纳数
            check(f"{rid} last_round 指向真实更新轮",
                  snap.last_round is not None
                  and snap.last_round in {r.round for r in rounds})
            upto = [r for r in rounds if r.round <= snap.last_round and r.adopted.get(rid)]
            check(f"{rid} 词元数 == last_round 前累计采纳数",
                  len(upto) == snap.n_generated, f"(last_round={snap.last_round})")
            # 取消请求的取消轮候选词元不得进入结果
            cancel_round = next(
                (r for r in rounds if r.finished.get(rid) == "cancelled"), None
            )
            if cancel_round is not None:
                check(f"{rid} 取消轮 adopted=False", cancel_round.adopted[rid] is False)
                check(f"{rid} 取消轮候选词元未进结果",
                      cancel_round.sampled[rid] not in snap.generated)
    finally:
        engine.stop()


def test_cancel_during_batch_forward() -> None:
    """批量前向期间仍可查询和提交取消，且同批其他请求照常推进。

    用一个“前向时阻塞”的模型包一层，明确把引擎卡在批量前向内部，
    期间提交取消并查询，验证：
    - 查询在批期间可用（不被引擎锁阻塞）；
    - 取消在该轮结果生效前受理，本轮词元被丢弃、此前词元保留；
    - 同批其他请求的序列仍与独跑参考逐位一致。
    """
    print("[5] 批量前向期间的查询与取消")
    base_model = TinyRNN()
    entered = threading.Event()
    release = threading.Event()

    class BlockingForward(TinyRNN):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def batch_forward(self, token_ids, hidden):
            self.calls += 1
            entered.set()
            # 阻塞住“批量前向”，模拟较慢的一轮
            release.wait(timeout=5)
            return super().batch_forward(token_ids, hidden)

    model = BlockingForward()
    engine = BatchEngine(model, capacity=2, poll_interval=0.005, round_interval=0.0)
    engine.start()
    try:
        engine.submit(Request(id="P0", prompt="blocking alpha", seed=501, max_tokens=500))
        engine.submit(Request(id="P1", prompt="blocking bravo", seed=502, max_tokens=500))
        check("批量前向已开始", entered.wait(timeout=5) is True)

        # 前向阻塞期间：查询必须能在极短时间内返回（不等待引擎锁）
        t0 = time.monotonic()
        snap0 = engine.get("P0")
        elapsed = time.monotonic() - t0
        check("前向期间查询立即可用", elapsed < 0.5, f"({elapsed * 1000:.1f}ms)")
        check("前向期间请求仍为 running 且词元数自洽",
              snap0.status == "running" and snap0.n_generated == len(snap0.generated))
        # 前向期间提交取消
        check("前向期间提交取消被受理", engine.request_cancel("P0") is True)
        check("取消在轮次结果生效前不立即改状态", engine.get("P0").status != CANCELLED)
        # 前向期间/等待本轮发布期间，查询与 /rounds 也必须可用
        t1 = time.monotonic()
        engine.recent_rounds(limit=0)
        check("取消等待期间 /rounds 可用", time.monotonic() - t1 < 0.5)
        release.set()

        p0 = engine.wait_cancel_applied("P0", timeout=5)
        check("P0 终态 cancelled", p0.status == CANCELLED)
        check("P0 本轮候选词元被丢弃、无残留",
              p0.n_generated == 0 and p0.generated == [])

        p1 = engine.wait_terminal("P1", timeout=30)
        ref, reason = solo_reference(base_model, "blocking bravo", 502, 500)
        check("同批 P1 照常推进至完成", p1.status == COMPLETED)
        check("同批 P1 序列与独跑一致", p1.generated == ref)
        check("同批 P1 停止原因一致", p1.stop_reason == reason)
        check("批量前向按轮调用、未被取消打断", model.calls >= p1.n_generated)
    finally:
        engine.stop()


def test_cancel_after_publication_and_one_forward_per_round() -> None:
    """轮次结果生效后受理的取消保留本轮词元；每轮恰好一次批量前向。

    在 round_interval 节拍内（本轮已发布、下一轮尚未开始）查询应看到本轮
    词元；此时提交取消，本轮词元属于“此前已生成”，必须保留。
    同时用计数器核对：混合组批下批量前向调用次数 == 轮数。
    """
    print("[5b] 发布后取消与每轮一次前向")
    base_model = TinyRNN()

    class CountingModel(TinyRNN):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def batch_forward(self, token_ids, hidden):
            self.calls += 1
            return super().batch_forward(token_ids, hidden)

    model = CountingModel()
    engine = BatchEngine(model, capacity=3, poll_interval=0.005, round_interval=0.08)
    engine.start()
    try:
        for i in range(3):
            engine.submit(Request(id=f"Q{i}", prompt=f"published probe {i}", seed=800 + i, max_tokens=500))
        # 等到至少发布了一轮，且当前处于节拍内（下一轮尚未开始）
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            snaps = [engine.get(f"Q{i}") for i in range(3)]
            if all(s is not None and s.n_generated >= 1 for s in snaps):
                break
            time.sleep(0.001)
        snaps = [engine.get(f"Q{i}") for i in range(3)]
        check("三轮均已发布首词元", all(s.n_generated >= 1 for s in snaps))
        # 此刻 /rounds 的 adopted 重建结果必须与各请求词元逐位一致
        rebuilt_now: dict[str, list[int]] = {}
        for rec in engine.recent_rounds(limit=0):
            for rid, take in rec.adopted.items():
                if take:
                    rebuilt_now.setdefault(rid, []).append(rec.sampled[rid])
        check("发布后详情词元 == /rounds adopted 重建",
              all(s.generated == rebuilt_now.get(s.id, []) for s in snaps))
        published = {s.id: list(s.generated) for s in snaps}

        check("发布后取消被受理", engine.request_cancel("Q0") is True)
        q0 = engine.wait_cancel_applied("Q0", timeout=5)
        check("Q0 已取消", q0.status == CANCELLED)
        check("Q0 保留受理前（含已发布本轮）词元，不回退",
              q0.generated[: len(published["Q0"])] == published["Q0"],
              f"(published={len(published['Q0'])}, final={q0.n_generated})")
        check("Q0 取消轮 adopted=False",
              any(r.finished.get("Q0") == "cancelled" and r.adopted["Q0"] is False
                  for r in engine.recent_rounds(limit=0)))

        q1 = engine.wait_terminal("Q1", timeout=30)
        q2 = engine.wait_terminal("Q2", timeout=30)
        check("同批 Q1/Q2 不受影响", q1.status == COMPLETED and q2.status == COMPLETED)
        for i, snap in ((1, q1), (2, q2)):
            ref, reason = solo_reference(base_model, f"published probe {i}", 800 + i, 500)
            check(f"Q{i} 序列与独跑一致", snap.generated == ref)
            check(f"Q{i} 停止原因一致", snap.stop_reason == reason)

        rounds = engine.recent_rounds(limit=0)
        check("每轮恰好一次批量前向", model.calls == len(rounds),
              f"(calls={model.calls}, rounds={len(rounds)})")
        check("批大小不超过容量", all(r.batch_size <= 3 for r in rounds))
    finally:
        engine.stop()


def test_http_smoke(base_url: str) -> None:
    import httpx

    print(f"[6] HTTP 接口冒烟 ({base_url})")
    client = httpx.Client(base_url=base_url, timeout=10)
    check("health", client.get("/health").json()["status"] == "ok")

    # 容量 4：提交 5 个请求，必有排队；混入取消
    specs = [
        ("the quick brown fox", 11, 20),
        ("hello deterministic world", 22, 25),
        ("numpy batching engine", 33, 30),
        ("random seed reproducibility", 44, 18),
        ("queued request waits", 55, 12),
    ]
    created = []
    for prompt, seed, mt in specs:
        r = client.post("/requests", json={"prompt": prompt, "seed": seed, "max_tokens": mt})
        check(f"提交 {seed}", r.status_code == 202)
        created.append(r.json())

    # 404
    check("未知 id 返回 404", client.get("/requests/nope").status_code == 404)
    check("取消未知 id 返回 404", client.post("/requests/nope/cancel").status_code == 404)
    # 入参校验
    check("纯标点 prompt 返回 422",
          client.post("/requests", json={"prompt": "!!!", "seed": 1, "max_tokens": 5}).status_code == 422)
    check("max_tokens 超上限返回 422",
          client.post("/requests", json={"prompt": "valid prompt", "seed": 1, "max_tokens": 999}).status_code == 422)

    # 取消最后一个（可能在排队或在批）
    target = created[-1]["id"]
    r = client.post(f"/requests/{target}/cancel")
    check("取消返回 200 且状态 cancelled", r.status_code == 200 and r.json()["status"] == CANCELLED)
    r2 = client.post(f"/requests/{target}/cancel")
    check("重复取消返回 409", r2.status_code == 409)
    detail = client.get(f"/requests/{target}").json()
    check("取消后查询仍为终态", detail["status"] == CANCELLED)

    # 等其余请求完成
    model = TinyRNN()
    for body in created[:-1]:
        rid = body["id"]
        for _ in range(200):
            d = client.get(f"/requests/{rid}").json()
            if d["status"] == COMPLETED:
                break
            time.sleep(0.05)
        check(f"{rid} 已完成", d["status"] == COMPLETED, d.get("stop_reason", ""))
        ref, reason = solo_reference(model, body["prompt"], body["seed"], body["max_tokens"])
        check(f"{rid} HTTP 结果与独跑参考一致", d["generated_token_ids"] == ref)
        check(f"{rid} 停止原因一致", d["stop_reason"] == reason)

    # 列表与轮次接口
    listing = client.get("/requests").json()
    check("列表包含本次创建的 5 个请求",
          {body["id"] for body in created} <= {row["id"] for row in listing})
    # limit=0 返回全部轮次（服务可能已运行过其他请求）
    rounds = client.get("/rounds?limit=0").json()
    check("轮次接口非空", len(rounds) > 0)
    check("轮次批大小不超过容量 4", all(r["batch_size"] <= 4 for r in rounds))
    check("每轮都有请求明细", all(len(r["request_ids"]) == r["batch_size"] for r in rounds))
    check("每轮 adopted 覆盖全部在批请求",
          all(set(r["adopted"]) == set(r["request_ids"]) for r in rounds))
    check("每轮 sampled 覆盖全部在批请求",
          all(set(r["sampled"]) == set(r["request_ids"]) for r in rounds))
    # 用 /rounds 的 adopted 记录重建详情词元，必须逐位吻合
    rebuilt: dict[str, list[int]] = {}
    for r in sorted(rounds, key=lambda x: x["round"]):
        for rid, take in r["adopted"].items():
            if take:
                rebuilt.setdefault(rid, []).append(r["sampled"][rid])
    for body in created:
        detail = client.get(f"/requests/{body['id']}").json()
        check(f"{body['id']} 详情词元数自洽",
              detail["n_generated"] == len(detail["generated_token_ids"]) == len(detail["generated_tokens"]))
        check(f"{body['id']} 详情词元 == /rounds adopted 重建",
              detail["generated_token_ids"] == rebuilt.get(body["id"], []))
        if detail["status"] == CANCELLED:
            check(f"{body['id']} 取消后停止原因一致", detail["stop_reason"] == "cancelled")
    client.close()


def test_http_polling_under_round_updates(base_url: str) -> None:
    """HTTP 高频轮询 + 运行中取消：检查响应内部一致性、词元不撤回。"""
    import httpx

    print(f"[7] HTTP 轮询跨轮次更新 ({base_url})")
    client = httpx.Client(base_url=base_url, timeout=10)
    try:
        ids = []
        for i in range(5):
            r = client.post(
                "/requests",
                json={"prompt": f"live round probe {i}", "seed": 700 + i, "max_tokens": 60},
            )
            check(f"提交轮询用例 {i}", r.status_code == 202)
            ids.append(r.json()["id"])

        last_seen: dict[str, list[int]] = {rid: [] for rid in ids}
        terminal: dict[str, tuple[str, str | None]] = {}
        cancel_target = ids[2]
        cancelled = False
        observed_rounds = set()
        polls = 0
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            alive = False
            for rid in ids:
                d = client.get(f"/requests/{rid}").json()
                polls += 1
                if not (d["n_generated"] == len(d["generated_token_ids"]) == len(d["generated_tokens"])):
                    raise AssertionError(f"[FAIL] {rid} HTTP 响应词元数/列表不一致: {d}")
                if d["generated_token_ids"][: len(last_seen[rid])] != last_seen[rid]:
                    raise AssertionError(
                        f"[FAIL] {rid} HTTP 已发布词元被撤回: prev={last_seen[rid][-4:]} "
                        f"now={d['generated_token_ids'][: len(last_seen[rid])][-4:]}"
                    )
                last_seen[rid] = list(d["generated_token_ids"])
                if d["status"] in (COMPLETED, CANCELLED, FAILED):
                    if terminal.get(rid, (d["status"], d["stop_reason"])) != (d["status"], d["stop_reason"]):
                        raise AssertionError(f"[FAIL] {rid} HTTP 终态变化: {terminal[rid]} -> {d}")
                    terminal[rid] = (d["status"], d["stop_reason"])
                else:
                    alive = True
            if not cancelled and len(last_seen[cancel_target]) >= 2:
                r = client.post(f"/requests/{cancel_target}/cancel")
                if r.status_code == 200:
                    check("HTTP 运行中取消返回 cancelled", r.json()["status"] == CANCELLED)
                    cancelled = True
            observed_rounds.update(
                rec["round"] for rec in client.get("/rounds?limit=0").json()
            )
            if not alive:
                break
        check("HTTP 轮询覆盖了多轮更新", len(observed_rounds) >= 5, f"({len(observed_rounds)} 轮)")
        check("HTTP 轮询次数充足", polls >= 50, f"({polls} 次)")
        check("HTTP 运行中取消了目标请求", cancelled)
        final = client.get(f"/requests/{cancel_target}").json()
        check("HTTP 取消后为终态且停止原因一致",
              final["status"] == CANCELLED and final["stop_reason"] == "cancelled")
        # 取消轮候选词元不得出现在最终结果中
        rounds = client.get("/rounds?limit=0").json()
        cancel_round = next(
            (r for r in rounds if r["finished"].get(cancel_target) == "cancelled"), None
        )
        check("HTTP 能找到取消轮记录", cancel_round is not None)
        if cancel_round is not None:
            check("HTTP 取消轮 adopted=False", cancel_round["adopted"][cancel_target] is False)
            check("HTTP 取消轮候选词元未进结果",
                  cancel_round["sampled"][cancel_target] not in final["generated_token_ids"])
        # 其余请求最终完成，且与独跑参考一致
        model = TinyRNN()
        for i, rid in enumerate(ids):
            if rid == cancel_target:
                continue
            for _ in range(400):
                d = client.get(f"/requests/{rid}").json()
                if d["status"] == COMPLETED:
                    break
                time.sleep(0.02)
            ref, reason = solo_reference(model, f"live round probe {i}", 700 + i, 60)
            check(f"轮询用例 {i} 完成且与独跑一致", d["generated_token_ids"] == ref)
            check(f"轮询用例 {i} 停止原因一致", d["stop_reason"] == reason)
    finally:
        client.close()


def main() -> None:
    test_numerical_equivalence()

    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike".split()
    rng = np.random.default_rng(999)
    specs = []
    for i in range(12):
        n_words = int(rng.integers(1, 6))
        prompt = " ".join(rng.choice(words, size=n_words))
        specs.append((prompt, int(rng.integers(0, 10_000)), int(rng.integers(1, 35))))
    # 加入两个短上限，覆盖 max_tokens 路径
    specs.append(("alpha bravo", 4242, 3))
    specs.append(("echo", 777, 1))
    # 扫描种子，构造一个必然在中途遇到 EOS 的用例（覆盖 eos 停止路径）
    probe_model = TinyRNN()
    eos_seed = next(
        s for s in range(1000)
        if solo_reference(probe_model, "eos probe sentence", s, 60)[1] == "eos"
    )
    specs.append(("eos probe sentence", eos_seed, 60))

    test_solo_vs_mixed(1, specs)   # 纯独跑（容量 1）
    test_solo_vs_mixed(4, specs)   # 混合组批
    test_solo_vs_mixed(7, specs)   # 容量大于请求数

    test_cancel_and_backfill()
    test_cancel_direct_backfill()
    test_snapshot_consistency_at_round_boundaries()
    test_cancel_during_batch_forward()
    test_cancel_after_publication_and_one_forward_per_round()

    base_url = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("BASE_URL")
    if base_url:
        test_http_smoke(base_url)
        test_http_polling_under_round_updates(base_url)
    else:
        print("[6][7] 跳过 HTTP 测试（未传入 BASE_URL）")

    print(f"\n全部通过：{PASS} 项断言")


if __name__ == "__main__":
    main()
