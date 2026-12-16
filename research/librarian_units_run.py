"""Resumable local controller; commits data before a cheap 120s stage5 gate wait.

No publication, app installation, user home, external messaging, or worker lifecycle
actions. A supervising worker inspects the final artifacts and sends worker_done.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

from librarian_gap_eval import read_jsonl, sha, write_json
from librarian_units_data import OUT, ROOT, HERE, lower_priority

FILES = ["research/.gitattributes", "research/librarian_units.py", "research/librarian_units_data.py",
         "research/librarian_units_fit.py", "research/librarian_units_run.py",
         "research/tests/test_librarian_units.py", str(OUT.relative_to(ROOT))]
GATE = ROOT / ".turnbook-handoff/stage5-done"


def state(**fields):
    write_json(OUT / "pipeline-state.json", {"at": time.time(), **fields})


def run_phase(script, *args):
    phase = "-".join(args).replace("--", "")
    folder = OUT / "logs"
    folder.mkdir(exist_ok=True)
    log = folder / (phase + ".log")
    state(status="running", phase=phase, log=str(log.relative_to(ROOT)))
    with log.open("a", encoding="utf-8") as output:
        done = subprocess.run([sys.executable, "-u", str(HERE / script), *args], cwd=ROOT,
              stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                            getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    if done.returncode:
        raise RuntimeError(f"PHASE_FAILED:{phase}:exit={done.returncode}:log={log}")


def commit(subject):
    # Only this task's explicit paths; other workers share main and the index.
    # Commit --only preserves unrelated staged changes in the shared checkout.
    result = subprocess.run(["git", "add", "--", *FILES], cwd=ROOT, capture_output=True)
    if result.returncode:
        raise RuntimeError("GIT_ADD_FAILED")
    result = subprocess.run(["git", "diff", "--cached", "--quiet", "--", *FILES], cwd=ROOT)
    if result.returncode == 0:
        return None
    result = subprocess.run(["git", "commit", "--only", "-m", subject, "--", *FILES], cwd=ROOT,
                            capture_output=True)
    if result.returncode:
        raise RuntimeError("GIT_COMMIT_FAILED")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def percent(value):
    return "—" if value is None else f"{100 * value:.1f}"


def report():
    manifests = {name: json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))
                 for name in ("manifest", "train", "export", "probe-manifest")}
    evaluations = {name: json.loads((OUT / f"evaluation-{name}.json").read_text(encoding="utf-8"))
                   for name in ("round2", "round3")}
    speeds = {name: json.loads((OUT / f"speed-{name}.json").read_text(encoding="utf-8"))
              for name in ("round2", "round3")}
    assert all(r["complete"] for r in evaluations.values())
    calls = read_jsonl(OUT / "calls.jsonl")
    counts = Counter(r["status"] for r in calls)
    usage = Counter()
    for r in calls:
        if r["status"] == "ok":
            usage.update({k: v for k, v in r.get("usage", {}).items() if isinstance(v, int)})
    accounting = {"attempts": counts["started"], "successful": counts["ok"],
                  "failed": counts["failed"], "timeout": counts["timeout"],
                  "without_terminal_record": counts["started"] - counts["ok"] - counts["failed"] - counts["timeout"],
                  "successful_usage": dict(usage), "limit": 400,
                  "reused_prior_conversations": 11, "currency_cost": None}
    accounting["successful_calls_with_usage"] = sum(r["status"] == "ok" and bool(r.get("usage")) for r in calls)
    accounting["successful_calls_without_usage"] = counts["ok"] - accounting["successful_calls_with_usage"]
    available_usage = Counter()
    for r in calls:
        if r["status"] in ("ok", "failed", "timeout"):
            available_usage.update({k: v for k, v in r.get("usage", {}).items() if isinstance(v, int)})
    accounting["available_usage_all_terminal_calls"] = dict(available_usage)
    accounting["calls_by_role"] = dict(Counter(r["role"] for r in calls if r["status"] == "started"))
    active, maximum_active = set(), 0
    for item in calls:
        if item["status"] == "started":
            assert item["call"] not in active
            active.add(item["call"])
            maximum_active = max(maximum_active, len(active))
        else:
            assert item["call"] in active, "CALL_TERMINAL_WITHOUT_START"
            active.remove(item["call"])
    assert not active and maximum_active <= 1, "SEQUENTIAL_CODEX_CALLS_REQUIRED"
    accounting["maximum_concurrent_codex_cli_calls"] = maximum_active
    accounting["validation_retry_records"] = len(read_jsonl(OUT / "retries.jsonl"))
    prior = read_jsonl(OUT / "reused-prior-calls.jsonl")
    prior_counts = Counter(r["status"] for r in prior)
    prior_usage = Counter()
    for r in prior:
        if r["status"] == "ok":
            prior_usage.update({k: v for k, v in r.get("usage", {}).items() if isinstance(v, int)})
    accounting["prior_run_separate"] = {"attempts": prior_counts["started"], "successful": prior_counts["ok"],
                 "failed": prior_counts["failed"], "timeouts": prior_counts["timeout"],
                 "status_counts": dict(prior_counts), "successful_usage": dict(prior_usage),
                 "legacy_round1_2_usage": "not available"}
    accounting["attempts_including_prior_run"] = counts["started"] + prior_counts["started"]
    assert accounting["attempts"] <= 400 and accounting["without_terminal_record"] == 0
    combined = {"complete": True, "three_tiers": {"1": "train", "2": ["dev", "test"],
                "3": ["unseen", "old_heldout", "probe"]}, "manifest": manifests["manifest"],
                "training": manifests["train"], "export": manifests["export"],
                "evaluations": evaluations, "speed": speeds, "calls": accounting,
                "benchmark_content_loaded": False, "published": False}
    for optional in ("optimizer_cpu_probe", "training-recovery", "gate-observed", "data-commit"):
        path = OUT / (optional + ".json")
        if path.exists():
            combined[optional] = json.loads(path.read_text(encoding="utf-8"))
    write_json(OUT / "report.json", combined)
    lines = ["# 사서 3차: 교환 단위 학습", "",
        "합성 데이터만 사용해 하나의 cross-encoder가 회상과 저장 관계 네 가지를 처리하도록 학습했다. "
        "원본 `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`에서 시작했으며 입력은 특수 토큰을 포함해 128토큰, "
        "회상 후보는 10개다. 가중치는 로컬 연구 폴더에만 보관하고 커밋·배포하지 않았다.", "",
        "로컬 산출물은 `weights/onnx/model.int8.onnx`와 `weights/onnx/sentencepiece.bpe.model`이다. "
        "출력 `logits`의 0번은 회상 관련성, 1~4번은 순서대로 newer_value·same_task·throwaway·unrelated이며 "
        "저장은 1~4번의 최댓값을 택한다. 파일 경로·해시·입출력 스키마는 export.json에 기록했다.", "",
        "회상 후보군은 각 문항의 정답과 어려운 오답을 포함하고 같은 대화의 다른 단위로 10개를 채운다. "
        "@1/@3/@5는 그 안에 적어도 한 정답이 있는 비율이다. 이는 후보가 이미 정답을 포함하는 조건의 재정렬 "
        "평가이며, 실제 제품 검색의 후보 회수율이나 최종 답변 정확도를 측정하지 않는다.", "",
        "## 저장 형식과 감사", "",
        "한 단위는 사용자 턴과 그 직후의 답변이다. 날짜·앱·명시적인 프로젝트 폴더·변경 파일·Did: 헤더는 "
        "모델 없이 만들고, 이전/다음 단위 ID와 질문에 독립적인 준비 텍스트를 저장한다. 명시되지 않은 앱/폴더는 "
        "unknown으로 남긴다. 원문과 메타데이터를 보존하며, 준비 텍스트는 최대 96토큰으로 양쪽 화자에 공간을 배정한다. "
        "저장 쌍은 각 단위를 62토큰으로 따로 준비해 두 화자의 내용을 유지한다. "
        "질문 또는 새 단위와 짝지을 때 특수 토큰 4개를 남기고 128토큰 안으로 결정적으로 자른다.", "",
        "기존 11개 대화에 91개를 추가해 중단된 102개 분량을 채웠고, 유효한 기존 합성 기록도 재사용했다. "
        "회상 라벨은 턴에서 교환으로 옮긴 후 정답/오답이 같은 단위로 합쳐지면 제외했다. 저장 라벨은 "
        "새 단위 전체를 기준으로 생성했다. 별도 Codex 호출로 원문 라벨을 감사하고, 실제 잘린 입력도 다시 감사했다. "
        "원문에서 라벨이 틀리거나 불명확한 예시는 제외했다. 준비 입력의 정보 손실은 별도로 표시해 "
        "학습에서는 제외하고 dev/test·미학습·HELD_OUT·probe 평가에서는 원문 라벨이 유효하면 분모에 남겼다. "
        "회상은 답의 문자열 자체가 미리보기에 없더라도 단위의 관련성을 판별할 문맥이 있으면 충분하다고 보았다.", "",
        "기존 원자료는 현재 학습 도메인과 HELD_OUT에 속하는 유효한 기록 전체를 회상에 재사용했다. "
        "기존 턴 감사 결과를 보존하고, 이 기록도 새 교환 단위의 후보 10개 전체를 별도 호출로 다시 감사했다. "
        "추가 재사용 기록의 저장 쌍은 만들지 않았다. dev/test에는 독립적인 새 대화를 사용했다.", "",
        "분할은 도메인 전체 단위다. HELD_OUT(모바일 게임·행사), seed bank·apiary, LongMemEval·LoCoMo는 "
        "학습과 선택에 넣지 않았다. 외부 벤치마크 내용은 이번 실행에서 읽지 않았다. seed bank·apiary 저장 probe는 "
        "평가 전용이며, 턴을 교환으로 합친 뒤 별도 감사해 남은 쌍만 평가한다.", "",
        f"최종 단위: {sum(1 for _ in (OUT / 'units.jsonl').open(encoding='utf-8')):,}개. "
        f"회상 문항 분포: `{json.dumps(manifests['manifest']['recall_counts'], ensure_ascii=False)}`.", "",
        "금지 도메인의 실질적인 하위 대화가 있는 학습/dev 기록은 전체 원문을 읽는 의미 감사로 격리했다. "
        f"격리 목록: `{json.dumps(manifests['manifest'].get('quarantined_forbidden_domain_histories', []))}`. "
        "메타데이터 분리와 의미 감사는 완전한 개념 비중복을 증명하지 않는다.", "",
        "## 학습과 선택", "",
        "하나의 공유 인코더와 5출력 헤드를 사용한다. 첫 출력은 회상 관련성(BCE), 나머지는 저장 네 관계(CE)다. "
        "회상은 모든 정답·어려운 오답과 쉬운 오답 2개를 학습하고, 두 작업의 노출 수를 맞춘다. "
        "기존 사전학습의 회상 출력 행을 보존하고 저장 출력 행은 초기화했다. 두 epoch, batch 4 이하, "
        "CPU 2스레드, BelowNormal이다. stage5-done 파일을 확인한 뒤에만 모델을 불렀다.", "",
        "AdamW는 같은 하이퍼파라미터의 CPU fused 구현을 사용했다. 합성 텐서 점검에서 기본 구현과 "
        "12회 업데이트 후 최대 차이는 약 2.9×10⁻¹¹이었다. 첫 epoch의 일부 진행을 버리고 체크포인트 0에서 "
        "재시작한 내역은 training-recovery.json에 보존했다. 이 점검은 전체 모델의 수치 동등성을 증명하지 않는다.", "",
        f"선택 epoch: **{manifests['train']['selected_epoch']}**. 합성 dev의 회상 @1과 저장 4분류 정확도를 "
        "동일 가중 평균하고 동점이면 이른 epoch를 택했다. 아래 최종 평가는 int8 ONNX와 SentencePiece 경로다. "
        "round2는 같은 입력에서 회상을 평가했고 저장은 3개 관계 질의의 점수에서 합성 dev로만 정한 임계값을 "
        "뺀 최대 양의 마진을 택하며, 없으면 unrelated로 분류했다. 저장 쌍당 round2는 3회, round3는 1회 추론한다.", ""]
    parity = manifests["export"]["parity"]
    lines += [f"4개 dev 입력의 FP32 ONNX/PyTorch 최대 로짓 차이는 {parity['model.onnx']['max_abs_logits_difference']:.3g}, "
              f"int8/PyTorch 차이는 {parity['model.int8.onnx']['max_abs_logits_difference']:.3g}였다. "
              "이 소량 점검에는 회상·저장 입력과 사용하지 않는 출력 채널도 함께 들어 있다. "
              "아래 표는 실제 int8 런타임에서 전체 평가 분할을 측정한 결과다.", ""]
    lines += ["round2 저장 질의는 관계 설명까지 128토큰에 포함하므로 단위 본문에 배정되는 토큰이 더 적다. "
              "round3의 4분류 헤드는 관계 질의 없이 두 단위 본문을 읽는다. 이 차이도 비교의 일부다.", ""]
    r3, r2 = (evaluations[name]["splits"] for name in ("round3", "round2"))
    probe_rel = r3["probe"]["save"]["all"]["per_relation"]
    summary = [
        f"미학습 도메인의 회상 @1은 {percent(r3['unseen']['recall']['all']['@1'])}%"
        f"(round2 {percent(r2['unseen']['recall']['all']['@1'])}%), 저장 4분류는 "
        f"{percent(r3['unseen']['save']['all']['accuracy'])}%"
        f"({percent(r2['unseen']['save']['all']['accuracy'])}%)였다. "
        "회상 @1은 합성 test와 HELD_OUT에서 round2와 같았고, HELD_OUT @3은 낮아졌다.", "",
        f"저장 정확도는 HELD_OUT {percent(r3['old_heldout']['save']['all']['accuracy'])}%, "
        f"seed bank·apiary probe {percent(r3['probe']['save']['all']['accuracy'])}%로 낮아졌다. "
        f"probe throwaway 재현율은 {percent(probe_rel['throwaway']['accuracy'])}%"
        f"(정답 {probe_rel['throwaway']['n']}쌍), same_task 이진 정확도는 "
        f"{percent(probe_rel['same_task']['one_vs_rest_accuracy'])}%로 다수 기준선 "
        f"{percent(probe_rel['same_task']['binary_majority_baseline'])}%보다 낮았다. "
        "합성 test의 높은 저장 점수가 모든 도메인으로 이어지지는 않았다.", ""]
    at = lines.index("## 저장 형식과 감사")
    lines[at:at] = summary
    for title, splits in (("1단계: 학습 기록", ("train",)),
                          ("2단계: 합성 dev / test", ("dev", "test")),
                          ("3단계: 미학습 도메인 / HELD_OUT / 평가 전용 저장 probe", ("unseen", "old_heldout", "probe"))):
        lines += ["## " + title, "", "| 분할 | 모델 | 회상 n | @1 % | @3 % | @5 % | 저장 n | 4분류 % | 학습 다수 % | 분할 다수 % |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for split in splits:
            for name in ("round2", "round3"):
                row = evaluations[name]["splits"][split]
                r, s = row["recall"].get("all", {}), row["save"].get("all", {})
                lines.append(f"| {split} | {name} | {r.get('n', 0)} | {percent(r.get('@1'))} | "
                    f"{percent(r.get('@3'))} | {percent(r.get('@5'))} | {s.get('n', 0)} | "
                    f"{percent(s.get('accuracy'))} | {percent(s.get('majority_baseline'))} | "
                    f"{percent(s.get('oracle_split_majority'))} |")
        lines += ["", "평가 분모에 남긴 준비 입력의 판별 문맥 손실 수:", ""]
        for split in splits:
            row = evaluations["round3"]["splits"][split]
            r, s = row["recall"].get("all", {}), row["save"].get("all", {})
            lines.append(f"- {split}: 회상 {r.get('input_insufficient_n', 0)}/{r.get('n', 0)}, "
                         f"저장 {s.get('input_insufficient_n', 0)}/{s.get('n', 0)}.")
        lines += ["", "| 저장 정답 수 | newer_value | same_task | throwaway | unrelated |",
                  "|---|---:|---:|---:|---:|"]
        for split in splits:
            per = evaluations["round3"]["splits"][split]["save"].get("all", {}).get("per_relation", {})
            lines.append(f"| {split} | " + " | ".join(str(per.get(label, {}).get("n", 0))
                for label in ("newer_value", "same_task", "throwaway", "unrelated")) + " |")
        lines += ["", "정답 수가 0인 관계의 재현율은 측정할 수 없다. 그 관계의 이진 정확도는 음성 사례에서의 오탐만 반영한다."]
        lines += ["", "관계별 일대나머지 이진 정확도이며, 괄호는 해당 평가 분할의 양/음 다수 클래스 기준선이다.", "",
                  "| 분할 | 모델 | newer_value % | same_task % | throwaway % | unrelated % |",
                  "|---|---|---:|---:|---:|---:|"]
        for split in splits:
            for name in ("round2", "round3"):
                s = evaluations[name]["splits"][split]["save"].get("all", {})
                values = []
                for label in ("newer_value", "same_task", "throwaway", "unrelated"):
                    entry = s.get("per_relation", {}).get(label, {})
                    values.append(f"{percent(entry.get('one_vs_rest_accuracy'))} ({percent(entry.get('binary_majority_baseline'))})")
                lines.append(f"| {split} | {name} | " + " | ".join(values) + " |")
        lines += ["", "관계별 재현율: 해당 정답 관계의 쌍에서 그 관계를 맞힌 비율이다.", "",
                  "| 분할 | 모델 | newer_value % | same_task % | throwaway % | unrelated % | macro % |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for split in splits:
            for name in ("round2", "round3"):
                s = evaluations[name]["splits"][split]["save"].get("all", {})
                values = [percent(s.get("per_relation", {}).get(label, {}).get("accuracy"))
                          for label in ("newer_value", "same_task", "throwaway", "unrelated")]
                lines.append(f"| {split} | {name} | " + " | ".join(values) + f" | {percent(s.get('macro_relation_accuracy'))} |")
        lines.append("")
    lines += ["관계별 이진 지표는 최종 4분류 예측을 일대나머지로 읽은 값이다. 4분류 기준선은 학습 세트의 다수 관계를 모든 평가 쌍에 "
        "예측하는 기준선을 사용했다. 분할 다수는 해당 분할의 정답 분포로 계산한 참고값이며 모델 선택에는 사용하지 않았다. "
        "관계별 기준선·분모·혼동행렬·언어별 수치는 report.json에 있다. "
        "dev는 선택에 사용했으므로 독립 시험 점수로 해석하지 않는다. test 도메인은 3차 학습에서 제외됐지만 "
        "기존 round2 학습에 포함됐을 수 있다. 학습 기록 점수는 암기 진단이다.", "",
        "## 실행 속도와 상주 RAM", "",
        "| 모델 | 언어 | TOP10 중앙값 s | p95 s | 추론 중 상주 증가 MB | 전체 상주 최대 MB |",
        "|---|---|---:|---:|---:|---:|"]
    for name, record in speeds.items():
        for lang, entry in record["recall"].items():
            lines.append(f"| {name} | {lang} | {entry['median_seconds']:.3f} | {entry['p95_seconds']:.3f} | "
                  f"{record['resident_delta_peak_bytes'] / 1e6:.1f} | {record['resident_peak_bytes'] / 1e6:.1f} |")
    lines += ["", "속도는 언어별 dev 3문항을 3회 반복한 관측이다. 저장된 준비 텍스트의 SentencePiece 인코딩과 추론을 재며, "
        "최초 모델 로드와 저장용 단위 구성은 지연 측정에서 제외했다. recall batch1·2스레드, save batch1·1스레드, "
        "스핀 비활성·BelowNormal이며, 저장 쌍의 네 관계를 모두 판정하는 시간을 재었다. RAM은 별도 프로세스에서 "
        "자료를 읽고 해제한 뒤 모델 로드 전과 비교한 상주 증가량이며 Python·ORT 자체의 전체 상주도 함께 제공한다. "
        "학습 시의 RAM과 배포 코어의 RAM을 뜻하지 않는다. 실행 환경별 설치 버전·모델 해시는 JSON을 참고한다.", ""]
    for name, record in speeds.items():
        lines.append(f"- {name}: 저장 4분류 중앙값 {record['save']['median_seconds']:.3f}s, "
              f"p95 {record['save']['p95_seconds']:.3f}s; 대기 CPU {record['idle_core_fraction']:.4f} core; "
              f"int8 {record['weights_bytes'] / 1e6:.1f}MB.")
        lines.append(f"  저장 쌍 사이를 CPU 시간 기준 0.36 core 목표로 쉬어 실제 {record['save']['paced_core_fraction']:.3f} core, "
                     f"휴식 포함 쌍당 {record['save']['paced_seconds_per_pair']:.3f}s였다.")
    lines += ["", "## Codex 호출과 로컬 재개", "",
        f"이번 작업 실제 시도 {accounting['attempts']}/400회, 성공 {accounting['successful']}회, "
        f"실패 {accounting['failed']}회, timeout {accounting['timeout']}회. "
        f"성공은 CLI 종료 기준이며, 자료 형식 검증 재시도 {accounting['validation_retry_records']}건도 포함한다. "
        f"성공 호출 토큰 합: `{json.dumps(dict(usage), ensure_ascii=False)}`. "
        "재사용한 이전 11개 대화의 생성 비용은 이번 호출 수와 구분한다. 실패 호출의 원격 토큰 소비와 금액은 제공되지 않아 추정하지 않았다.", "",
        f"이전 실행 장부를 포함한 시도 수는 {accounting['attempts_including_prior_run']}회다. "
        f"이전 장부의 성공/시도는 {prior_counts['ok']}/{prior_counts['started']}회이며 별도 토큰 합은 report.json에 있다.", "",
        "```powershell", "python research/librarian_units_data.py all",
        "# 데이터·감사 완료 후 커밋, stage5-done까지 120초마다 확인",
        "python research/librarian_units_run.py --prepared", "```", "",
        "이 명령은 현재 로컬 가중치가 있는 실행의 재개용이다. 실제 CPU optimizer 전환 시에는 "
        "`--prepared --resume-epoch 0`으로 재시작했다. 가중치가 없는 체크아웃에서 새 학습을 할 때는 "
        "최종 로그와 분리한 연구 실행에 데이터와 프로토콜을 재사용해야 한다.", "",
        "원본 자료·감사 결과·입력 해시·고정 도메인 배정은 protocol.json과 manifest.json에 있다. "
        "로컬 weights/는 git에서 제외한다. push/tag/release나 실제 앱·사용자 메모리에는 접근하지 않았다."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-pid", type=int)
    parser.add_argument("--prepared", action="store_true")
    parser.add_argument("--resume-epoch", type=int, default=-1)
    args = parser.parse_args()
    lower_priority()
    try:
        if args.generation_pid:
            import psutil
            while psutil.pid_exists(args.generation_pid):
                state(status="waiting_for_generation", pid=args.generation_pid)
                time.sleep(60)
            expected = len(json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))["histories"])
            actual = len(list((OUT / "bundles").glob("*.json")))
            if actual != expected:
                raise RuntimeError(f"GENERATION_INCOMPLETE:{actual}/{expected}")
        if not args.prepared:
            run_phase("librarian_units_data.py", "audit_inputs")
            run_phase("librarian_units_data.py", "probe")
            run_phase("librarian_units_data.py", "pairs")
            data_commit = commit("research: add audited exchange-unit librarian round3 data")
            write_json(OUT / "data-commit.json", {"commit": data_commit, "manifest_sha256": sha(OUT / "manifest.json")})
        while not GATE.is_file():
            state(status="waiting_for_stage5_done", gate=str(GATE), check_every_seconds=120,
                  data_manifest_sha256=sha(OUT / "manifest.json"))
            time.sleep(120)
        gate_record = OUT / "gate-observed.json"
        if gate_record.exists():
            observed = json.loads(gate_record.read_text(encoding="utf-8"))
            observed.setdefault("controller_rechecks", []).append({"sha256": sha(GATE),
                "observed_at": time.time(), "before_this_controller_model_stages": True})
        else:
            observed = {"path": str(GATE.relative_to(ROOT)), "sha256": sha(GATE),
                        "observed_at": time.time(), "before_any_model_load": True}
        write_json(gate_record, observed)
        train_log = OUT / "train.json"
        if not train_log.exists() or not json.loads(train_log.read_text(encoding="utf-8")).get("complete"):
            resume = ["--resume-epoch", str(args.resume_epoch)] if args.resume_epoch >= 0 else []
            run_phase("librarian_units_fit.py", "train", *resume)
        if not (OUT / "export.json").exists():
            run_phase("librarian_units_fit.py", "export")
        for name in ("round2", "round3"):
            run_phase("librarian_units_fit.py", "evaluate", "--model", name)
            run_phase("librarian_units_fit.py", "speed", "--model", name)
        report()
        state(status="complete", report_sha256=sha(OUT / "report.json"))
        final_commit = commit("research: report round3 shared librarian model and int8 comparison")
        print(json.dumps({"complete": True, "commit": final_commit}), flush=True)
    except Exception as error:
        state(status="failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
