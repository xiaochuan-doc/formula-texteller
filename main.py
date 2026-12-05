import shutil
import zipfile
from pathlib import Path
from collections.abc import Mapping

import pymupdf
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download

from texteller.api import load_latexdet_model, latex_detect


# ============================================================
# 1. 配置
# ============================================================

# Hugging Face 数据集仓库
REPO_ID = "xiaochuan-dev/raw-pdf"
REPO_TYPE = "dataset"

# PDF 文件名
PDF_FILENAME = "26李艳芳900题-数一习题册.pdf"

# Hugging Face Token
# 如果仓库是公开的，可以保持 None
HF_TOKEN = None

# PDF 渲染 DPI
RENDER_DPI = 250

# TexTeller 检测模型的输入尺寸
# 官方预处理会将图片缩放到 1600x1600
MODEL_INPUT_SIZE = 1600

# 检测器默认置信度阈值为 0.5
MIN_SCORE = 0.50

# 裁剪框额外扩展的像素
CROP_PADDING = 5

# 输出目录
DATA_DIR = Path("./data")

PAGE_DIR = DATA_DIR / "pages" / Path(PDF_FILENAME).stem
FORMULA_DIR = DATA_DIR / "formulas" / Path(PDF_FILENAME).stem

# 最终统一 ZIP
ZIP_PATH = DATA_DIR / "formulas.zip"


# ============================================================
# 2. 下载 PDF
# ============================================================

def download_pdf() -> Path:
    print("\n========== 下载 PDF ==========")

    api = HfApi(token=HF_TOKEN)

    files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
    )

    if PDF_FILENAME not in files:
        raise FileNotFoundError(
            f"仓库中不存在文件：{PDF_FILENAME}\n"
            f"仓库：{REPO_ID}"
        )

    pdf_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=PDF_FILENAME,
        repo_type=REPO_TYPE,
        token=HF_TOKEN,
    )

    pdf_path = Path(pdf_path)

    print(f"[下载完成] {pdf_path}")

    return pdf_path


# ============================================================
# 3. PDF 渲染为图片
# ============================================================

def render_pdf(pdf_path: Path) -> list[Path]:
    print("\n========== PDF 页面渲染 ==========")

    PAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 清理之前的页面图片
    for file in PAGE_DIR.glob("page_*.png"):
        file.unlink()

    doc = pymupdf.open(pdf_path)

    scale = RENDER_DPI / 72
    matrix = pymupdf.Matrix(scale, scale)

    page_images = []

    total_pages = len(doc)

    for page_index, page in enumerate(doc):
        page_number = page_index + 1

        pix = page.get_pixmap(
            matrix=matrix,
            alpha=False,
        )

        image_path = PAGE_DIR / f"page_{page_number:04d}.png"

        pix.save(str(image_path))

        page_images.append(image_path)

        print(
            f"[渲染] {page_number}/{total_pages} "
            f"{pix.width}x{pix.height}"
        )

    doc.close()

    print(f"[渲染完成] 共 {len(page_images)} 页")

    return page_images


# ============================================================
# 4. 读取 TexTeller Bbox
# ============================================================

def get_bbox_values(bbox):
    """
    兼容 TexTeller Bbox 对象、字典和 NamedTuple。

    TexTeller 检测结果的构造顺序为：
        Bbox(x, y, height, width, label, score)
    """

    if hasattr(bbox, "_asdict"):
        values = bbox._asdict()

    elif isinstance(bbox, Mapping):
        values = bbox

    elif hasattr(bbox, "__dict__"):
        values = vars(bbox)

    else:
        values = None

    if values is not None:

        def get_value(names, default=None):
            for name in names:
                if name in values:
                    return values[name]
            return default

        x = get_value(("x", "xmin", "left"))
        y = get_value(("y", "ymin", "top"))

        width = get_value(("w", "width"))
        height = get_value(("h", "height"))

        label = get_value(("label", "class_name", "category"), "unknown")
        score = get_value(("score", "confidence"), 1.0)

    else:
        # NamedTuple / 普通序列
        values = list(bbox)

        if len(values) < 6:
            raise ValueError(f"无法解析 TexTeller 检测框：{bbox}")

        x, y, height, width, label, score = values[:6]

    if None in (x, y, width, height):
        raise ValueError(f"检测框缺少坐标信息：{bbox}")

    return (
        float(x),
        float(y),
        float(width),
        float(height),
        str(label),
        float(score),
    )


# ============================================================
# 5. 坐标转换
# ============================================================

def convert_bbox_to_original(
    bbox,
    original_width: int,
    original_height: int,
):
    """
    TexTeller 官方预处理会将原图强制缩放到 1600x1600。

    因此需要将检测坐标映射回原图尺寸。
    """

    x, y, width, height, label, score = get_bbox_values(bbox)

    scale_x = original_width / MODEL_INPUT_SIZE
    scale_y = original_height / MODEL_INPUT_SIZE

    x1 = x * scale_x
    y1 = y * scale_y

    x2 = (x + width) * scale_x
    y2 = (y + height) * scale_y

    return x1, y1, x2, y2, label, score


# ============================================================
# 6. 裁剪公式图片
# ============================================================

def crop_formula(
    image: Image.Image,
    bbox,
    output_path: Path,
):
    image_width, image_height = image.size

    x1, y1, x2, y2, label, score = convert_bbox_to_original(
        bbox,
        image_width,
        image_height,
    )

    # 扩展裁剪区域
    x1 = int(max(0, x1 - CROP_PADDING))
    y1 = int(max(0, y1 - CROP_PADDING))

    x2 = int(min(image_width, x2 + CROP_PADDING))
    y2 = int(min(image_height, y2 + CROP_PADDING))

    # 无效检测框
    if x2 <= x1 or y2 <= y1:
        return False

    crop = image.crop((x1, y1, x2, y2))

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    crop.save(output_path, format="PNG")

    return True


# ============================================================
# 7. 检测所有页面
# ============================================================

def detect_and_crop(page_images: list[Path]):
    print("\n========== 加载 TexTeller 公式检测模型 ==========")

    # 只加载公式检测模型
    # 不加载公式识别模型
    detector = load_latexdet_model()

    print("[模型加载完成]")

    # 清理之前的公式图片
    if FORMULA_DIR.exists():
        shutil.rmtree(FORMULA_DIR)

    FORMULA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_formula_count = 0

    for page_index, image_path in enumerate(page_images):
        page_number = page_index + 1

        print(
            f"\n[检测页面] "
            f"{page_number}/{len(page_images)}"
        )

        # 读取页面图片
        with Image.open(image_path) as source:
            image = source.convert("RGB")

        # TexTeller 公式位置检测
        boxes = latex_detect(
            str(image_path),
            detector,
        )

        print(f"[检测结果] {len(boxes)} 个候选公式")

        page_formula_count = 0

        for box_index, bbox in enumerate(boxes):
            x1, y1, x2, y2, label, score = convert_bbox_to_original(
                bbox,
                image.width,
                image.height,
            )

            if score < MIN_SCORE:
                continue

            output_name = (
                f"page_{page_number:04d}_"
                f"formula_{box_index + 1:04d}_"
                f"{label}.png"
            )

            output_path = FORMULA_DIR / output_name

            success = crop_formula(
                image=image,
                bbox=bbox,
                output_path=output_path,
            )

            if success:
                page_formula_count += 1
                total_formula_count += 1

                print(
                    f"  [裁剪] {output_name} "
                    f"score={score:.3f}"
                )

        image.close()

        print(
            f"[页面完成] 第 {page_number} 页，"
            f"裁剪 {page_formula_count} 个公式"
        )

    print("\n========== 检测结束 ==========")
    print(f"总页面数：{len(page_images)}")
    print(f"公式图片数：{total_formula_count}")

    return total_formula_count


# ============================================================
# 8. 将所有公式图片打包到一个 ZIP
# ============================================================

def make_zip():
    print("\n========== 打包公式图片 ==========")

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 删除旧 ZIP，避免混入之前的结果
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    formula_images = sorted(
        FORMULA_DIR.rglob("*.png")
    )

    if not formula_images:
        print("[警告] 没有检测到公式图片，不生成空 ZIP")
        return

    with zipfile.ZipFile(
        ZIP_PATH,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as zip_file:

        for image_path in formula_images:

            # ZIP 内保留相对路径
            # 方便区分不同 PDF 的结果
            arcname = image_path.relative_to(FORMULA_DIR)

            zip_file.write(
                image_path,
                arcname=str(arcname),
            )

    print(f"[ZIP 完成] {ZIP_PATH.resolve()}")
    print(f"[打包图片数] {len(formula_images)}")
    print(f"[ZIP 大小] {ZIP_PATH.stat().st_size / 1024 / 1024:.2f} MB")


# ============================================================
# 9. 主程序
# ============================================================

def main():
    print("=" * 60)
    print("TexTeller PDF 公式检测与裁剪")
    print("=" * 60)

    # 1. 下载 PDF
    pdf_path = download_pdf()

    # 2. 渲染 PDF
    page_images = render_pdf(pdf_path)

    # 3. 检测公式并裁剪
    total_formula_count = detect_and_crop(page_images)

    # 4. 所有页面处理完成后，统一打包一次
    if total_formula_count > 0:
        make_zip()
    else:
        print("\n[结束] 没有检测到公式图片，不生成 ZIP")

    print("\n========== 全部完成 ==========")


if __name__ == "__main__":
    main()