"""Render the README comparisons with Matplotlib and a Korean TTF font.

Run: python demo/plot_readme_results.py "C:/Windows/Fonts/malgun.ttf"
"""

from pathlib import Path
import argparse

from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import matplotlib.pyplot as plt

# Published aggregate values. Source links appear beside each figure in README.md.
MODELS = ("다국어 MPNet INT8", "E5-small ONNX", "EmbeddingGemma Q4")
E5_MODELS = ("E5 초기", "E5 학습 후")
LIBRARIANS = ("사서 2차 INT8", "사서 3차 INT8")
SLATE, BLUE, TEAL = "#4d6381", "#235ad0", "#007767"

# research/runs/graph-v9.21-korean/embed_probe_cross.txt
LOCOMO = (
    ("영어 → 영어", (75.6, 80.4, 90.2)),
    ("한국어 → 한국어", (67.5, 81.3, 86.9)),
    ("한국어 → 영어", (70.6, 67.4, 87.8)),
    ("영어 → 한국어", (71.6, 74.1, 88.1)),
)

# research/bilingual_memory/REPORT.md
EMBEDDING_MODELS = (*E5_MODELS, "EmbeddingGemma Q4")
EMBEDDING = (
    ("Recall@10", (94.5, 97.4, 99.6)),
    ("Recall@30", (98.2, 98.2, 99.6)),
    ("MRR@10", (80.3, 79.6, 85.9)),
)
CONTEXT = (
    ("질문만", (37.1, 36.4)),
    ("직전 문맥", (69.3, 67.4)),
    ("독립형 검색어", (80.3, 79.6)),
)
CROSS_LANGUAGE = (
    ("한국어 → 영어", (21.6, 13.4)),
    ("영어 → 한국어", (47.6, 49.4)),
)
NORMALIZATION = (
    ("벡터 내적", (62.1,)),
    ("L2 정규화 · 코사인", (80.3,)),
)

# docs/librarian.md
LIBRARIAN_TOP1 = (
    ("합성 시험 122문항", (91.8, 91.8)),
    ("미학습 분야 284문항", (89.8, 93.3)),
    ("기존 격리 377문항", (87.0, 87.0)),
)
LIBRARIAN_TOP3 = (("기존 격리 377문항", (97.3, 96.6)),)

# research/runs/graph-v9.14-full500-mpnet8-gemma{,-c120k}/comparison.json
LONGMEMEVAL = (
    ("15,000자 · 3,119토큰", (91.8,)),
    ("120,000자 · 25,093토큰", (93.0,)),
)


def draw_panel(axis, title, rows, colors):
    axis.set_title(title, loc="left", weight="bold", fontsize=12, pad=9)
    axis.set_xlim(0, 100)
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xticks(range(0, 101, 20))
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    axis.set_yticks(range(len(rows)), [label for label, _ in rows])
    axis.tick_params(axis="x", length=0, labelsize=10, pad=5, colors="#44566d")
    axis.tick_params(axis="y", length=0, labelsize=11, pad=10, colors="#182c46")
    axis.grid(axis="x", color="#dee5ed", linewidth=0.9)
    axis.set_axisbelow(True)
    axis.set_facecolor("#f2f6fa")
    for spine in axis.spines.values():
        spine.set_visible(False)

    height = 0.72 / len(colors)
    for row, (_, values) in enumerate(rows):
        for index, (value, color) in enumerate(zip(values, colors, strict=True)):
            y = row + (index - (len(colors) - 1) / 2) * height
            axis.barh(y, value, height=height * 0.87, color=color)
            is_near_right_edge = value >= 89
            axis.annotate(
                f"{value:.1f}%",
                (value, y),
                xytext=(-6 if is_near_right_edge else 6, 0),
                textcoords="offset points",
                ha="right" if is_near_right_edge else "left",
                va="center",
                color="white" if is_near_right_edge else "#152840",
                fontsize=10,
                weight="bold",
            )


def make_figure(filename, title, subtitle, panels, colors, legend=()):
    row_counts = [len(rows) for _, rows in panels]
    rows_total = sum(row_counts)
    row_height = 0.78 if len(colors) == 3 else 0.66
    panel_space = 0.72
    top_space = 1.53 if legend else 1.26
    bottom_space = 0.42
    height = top_space + bottom_space + row_height * rows_total + panel_space * (len(panels) - 1)
    fig = plt.figure(figsize=(9.6, height), facecolor="white")
    fig.text(0.035, 1 - 0.24 / height, title, va="top", fontsize=23, weight="bold")
    fig.text(0.035, 1 - 0.71 / height, subtitle, va="top", fontsize=11, color="#44566d")
    if legend:
        handles = [Patch(facecolor=c, label=name) for c, name in zip(colors, legend, strict=True)]
        fig.legend(
            handles=handles,
            ncols=len(handles),
            loc="upper left",
            bbox_to_anchor=(0.035, 1 - 0.99 / height),
            frameon=False,
            borderaxespad=0,
            fontsize=11,
        )

    top = height - top_space
    for (panel_title, rows), row_count in zip(panels, row_counts, strict=True):
        panel_height = row_height * row_count
        axis = fig.add_axes((0.26, (top - panel_height) / height, 0.69, panel_height / height))
        draw_panel(axis, panel_title, rows, colors[:len(rows[0][1])])
        top -= panel_height + panel_space

    fig.savefig(Path(__file__).with_name(filename), dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", type=Path, help="path to a font with Korean glyphs")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    font_manager.fontManager.addfont(args.font)
    font_family = font_manager.FontProperties(fname=args.font).get_name()
    plt.rcParams.update({"font.family": font_family, "text.color": "#132844"})

    make_figure(
        "embedding-locomo.png",
        "어떤 임베딩이 근거 턴을 잘 찾았나",
        "LoCoMo 4개 대화 · 조건별 582문항 · 대화 내 전체 턴을 코사인 유사도로 정렬",
        (("Hit@30 · 근거 턴을 하나라도 찾은 질문", LOCOMO),),
        (SLATE, BLUE, TEAL),
        MODELS,
    )
    embedding_panels = tuple(
        (
            metric,
            tuple((model, (value,)) for model, value in zip(EMBEDDING_MODELS, values, strict=True)),
        )
        for metric, values in EMBEDDING
    )
    make_figure(
        "embedding-training.png",
        "E5 학습 후, 더 많이 찾았지만 첫 근거는 밀렸다",
        "독립형 검색어 · 정답이 있는 한·영 136문항 · 근거 언어의 고정 후보 174개 또는 207개",
        embedding_panels,
        (TEAL,),
    )
    make_figure(
        "embedding-context.png",
        "생략된 대상을 검색어에 넣었을 때",
        "동일한 고정 후보에서 비교 · 초기 E5와 PyTorch 2에폭 · 질의 방식은 코사인 유사도",
        (
            ("전체 MRR@10 · 정답이 있는 136문항", CONTEXT),
            ("교차언어 MRR@10 · 직전 문맥 · 방향별 16문항", CROSS_LANGUAGE),
            ("유사도 계산만 비교 · 초기 E5 · 독립형 검색어 · 136문항", NORMALIZATION),
        ),
        (SLATE, BLUE),
        E5_MODELS,
    )
    make_figure(
        "librarian-checkpoints.png",
        "사서 2차와 3차의 재정렬 비교",
        "한국어·영어·혼용 합성 대화 · 같은 정답 포함 후보 10개 · 입력 128토큰",
        (("Top1 · 1위에 정답", LIBRARIAN_TOP1), ("Top3 · 3위 이내에 정답", LIBRARIAN_TOP3)),
        (SLATE, BLUE),
        LIBRARIANS,
    )
    make_figure(
        "longmemeval-answers.png",
        "이전 릴리스의 LongMemEval 답변 정확도",
        "턴북 0.10.0 · 영어 500문항 · gpt-5-mini 답변 · 공식 gpt-4o 채점",
        (("근거 묶음 문자 한도 · 문항당 토큰 중앙값", LONGMEMEVAL),),
        (TEAL,),
    )


if __name__ == "__main__":
    main()
