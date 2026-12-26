"""CT Physics Simulator
설치: pip install streamlit numpy matplotlib scikit-image
실행: streamlit run app.py
"""
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib import font_manager
from skimage.data import shepp_logan_phantom
from skimage.draw import disk
from skimage.transform import iradon, radon, resize

# ---------- 공통 설정 ----------
installed = {f.name for f in font_manager.fontManager.ttflist}
for name in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
    if name in installed:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

SIZE = 256


# ---------- 공통 함수 ----------
@st.cache_data
def make_phantom(kind):
    """가상의 단면 영상 (값은 상대적인 감쇠계수)"""
    if kind == "Shepp-Logan 머리 모형":
        return resize(shepp_logan_phantom(), (SIZE, SIZE), anti_aliasing=True)
    img = np.zeros((SIZE, SIZE))
    for center, radius, value in [
        ((128, 128), 100, 0.3),  # 연조직
        ((100, 95), 25, 1.0),    # 뼈처럼 감쇠가 큰 물체
        ((155, 160), 30, 0.1),   # 감쇠가 작은 물체
        ((165, 90), 8, 0.7),     # 작은 물체
    ]:
        img[disk(center, radius, shape=img.shape)] = value
    return img


def angles(n):
    """0°~180°를 n등분 (180°는 0°와 같은 정보라서 제외)"""
    return np.linspace(0, 180, n, endpoint=False)


@st.cache_data
def project(img, n):
    return radon(img, theta=angles(n), circle=True)


@st.cache_data
def reconstruct(sino, n, filter_name):
    return iradon(sino, theta=angles(n), filter_name=filter_name, circle=True)


def mse(original, result):
    """재구성이 이루어지는 원 내부에서만 오차 계산"""
    mask = np.zeros(original.shape, dtype=bool)
    mask[disk((SIZE / 2, SIZE / 2), SIZE / 2, shape=mask.shape)] = True
    return float(np.mean((original[mask] - result[mask]) ** 2))


def show_images(items):
    """items: (제목, 영상, vmin, vmax, 색상표) 목록"""
    fig, axes = plt.subplots(1, len(items), figsize=(4 * len(items), 4), squeeze=False)
    for ax, (title, img, vmin, vmax, cmap) in zip(axes[0], items):
        ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)


# ---------- 화면 ----------
st.set_page_config(page_title="CT Physics Simulator", layout="wide")
st.title("CT Physics Simulator")

kind = st.sidebar.selectbox("단면 모형 (2, 3번 탭)", ["Shepp-Logan 머리 모형", "원형 물체 모형"])
phantom = make_phantom(kind)

tab1, tab2, tab3 = st.tabs(["X선 감쇠", "투영 데이터", "영상 재구성"])

# ---------- 1. 감쇠 ----------
with tab1:
    st.latex(r"I = I_0 e^{-\mu x}")
    c1, c2 = st.columns(2)
    mu = c1.slider("선감쇠계수 μ (cm⁻¹)", 0.01, 1.00, 0.20, 0.01)
    x = c2.slider("두께 x (cm)", 0.0, 30.0, 5.0, 0.5)
    ratio = np.exp(-mu * x)

    m1, m2, m3 = st.columns(3)
    m1.metric("투과율 I/I₀", f"{ratio:.2%}")
    m2.metric("감쇠량 μx = -ln(I/I₀)", f"{mu * x:.2f}")
    m3.metric("반가층 (세기가 절반이 되는 두께)", f"{np.log(2) / mu:.2f} cm")

    thickness = np.linspace(0, 30, 300)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(thickness, np.exp(-mu * thickness))
    ax.plot(x, ratio, "ro")
    ax.set_xlabel("두께 x (cm)")
    ax.set_ylabel("투과율 $I/I_0$")
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("CT는 측정한 I/I₀에 -ln을 취해, X선 경로를 따라 더해진 μ값(감쇠량)을 얻습니다.")

# ---------- 2. 투영 ----------
with tab2:
    n = st.slider("투영 횟수", 2, 180, 90, key="n_proj")
    st.write(f"각도 간격: **{180 / n:.2f}°**")
    sino = project(phantom, n)
        angle = st.select_slider(
        "살펴볼 투영 각도",
        options=list(range(n)),
        format_func=lambda i: f"{i * 180 / n:.1f}°",
        key=f"angle_{n}",
    )
    show_images([("원본 단면", phantom, 0, 1, "gray")])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(sino[:, angle])
    a1.set_title(f"{angles(n)[angle]:.1f}° 방향의 투영")
    a1.set_xlabel("검출기 위치 (픽셀)")
    a1.set_ylabel("감쇠량 (상대값)")
    a2.imshow(sino, cmap="gray", aspect="auto",
              extent=(0, 180, sino.shape[0], 0))
    a2.set_title("시노그램")
    a2.set_xlabel("투영 각도 (°)")
    a2.set_ylabel("검출기 위치 (픽셀)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ---------- 3. 재구성 ----------
with tab3:
    n = st.slider("투영 횟수", 2, 180, 30, key="n_recon")
    sino = project(phantom, n)
    fbp = reconstruct(sino, n, "ramp")
    bp = reconstruct(sino, n, None)

    st.subheader("필터의 효과")
    # 단순 역투영은 값의 크기가 달라서 자체 밝기 범위로 표시
    show_images([
        ("원본", phantom, 0, 1, "gray"),
        ("단순 역투영 (필터 없음)", bp, None, None, "gray"),
        (f"FBP ({n}회)", fbp, 0, 1, "gray"),
        ("오차 |원본 - FBP|", np.abs(phantom - fbp), 0, 0.3, "magma"),
    ])
    st.metric("FBP의 MSE", f"{mse(phantom, fbp):.5f}")

    st.subheader("투영 횟수 비교: 12회, 30회, 90회")
    counts = [12, 30, 90]
    results = [reconstruct(project(phantom, c), c, "ramp") for c in counts]
    show_images([(f"{c}회 ({180 // c}° 간격)", r, 0, 1, "gray")
                 for c, r in zip(counts, results)])
    st.table({
        "투영 횟수": counts,
        "각도 간격 (°)": [180 // c for c in counts],
        "MSE": [f"{mse(phantom, r):.5f}" for r in results],
    })

    st.subheader("투영 횟수에 따른 MSE 변화")
    many = [6, 9, 12, 18, 30, 45, 60, 90, 120, 180]
    errors = [mse(phantom, reconstruct(project(phantom, c), c, "ramp")) for c in many]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(many, errors, "o-")
    ax.set_xlabel("투영 횟수")
    ax.set_ylabel("MSE")
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

st.divider()
st.caption("모형의 가정: 단색 X선, 평행빔, 산란·측정 잡음 없음")
