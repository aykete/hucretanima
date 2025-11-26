import cv2
import numpy as np
from itertools import product

# Goruntu yukle
img = cv2.imread('unnamed2.png')
if img is None:
    print("Hata: Goruntu yuklenemedi!")
    exit()

print("=" * 50)
print("KORNEA HUCRE SAYICI + DEEP LEARNING")
print("=" * 50)
print()

# Cellpose model (lazy loading)
cellpose_model = None

def load_cellpose():
    global cellpose_model
    if cellpose_model is None:
        print("Cellpose modeli yukleniyor (ilk seferde ~170MB indirilir)...")
        from cellpose import models
        import torch
        # M1/M2/M3 Mac için MPS backend
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            print("Apple Silicon GPU (MPS) kullaniliyor")
        else:
            device = None
            print("CPU kullaniliyor")
        cellpose_model = models.CellposeModel(gpu=True, device=device)
        print("Model yuklendi!")
    return cellpose_model

print("1. ADIM: Alan Secimi")
print("   - Fareyle dikdortgen cizin")
print("   - ENTER: Onayla")
print("-" * 50)

# Alan secimi
roi_rect = cv2.selectROI("Alan Sec (ENTER=Onayla)", img, fromCenter=False, showCrosshair=True)
cv2.destroyWindow("Alan Sec (ENTER=Onayla)")

x, y, w, h = roi_rect

if w == 0 or h == 0:
    print("Alan secilmedi, program kapaniyor.")
    exit()

print(f"\nSecilen alan: {w}x{h} piksel")
print()
print("2. ADIM: Hucre Sayimi")
print("-" * 50)
print("ALGORITMALAR:")
print("  0: Sinir    - Kenar tespiti (Canny)")
print("  1: Petek    - Bal petegi")
print("  2: CELLPOSE - Deep Learning (EN IYI)")
print("-" * 50)
print("TUSLAR: O=Optimize | S=Kaydet | R=Yeni Alan | Q=Cik")
print("=" * 50)

# Secilen alani kes
roi_img = img[y:y+h, x:x+w].copy()

DISPLAY_HEIGHT = roi_img.shape[0]
DISPLAY_WIDTH = roi_img.shape[1]

cv2.namedWindow('Hucre Sayici', cv2.WINDOW_NORMAL)

def nothing(val):
    pass

# Varsayilan degerler
default_params = {
    'algo': 2,          # Cellpose (varsayilan)
    'param1': 30,       # Cellpose: diameter
    'param2': 3,
    'min_a': 100,
    'max_a': 800,
    'temiz': 2
}

# Trackbar'lar
cv2.createTrackbar('Algoritma', 'Hucre Sayici', default_params['algo'], 2, nothing)
cv2.createTrackbar('Ayar 1', 'Hucre Sayici', default_params['param1'], 100, nothing)
cv2.createTrackbar('Ayar 2', 'Hucre Sayici', default_params['param2'], 20, nothing)
cv2.createTrackbar('En Kucuk', 'Hucre Sayici', default_params['min_a'], 500, nothing)
cv2.createTrackbar('En Buyuk', 'Hucre Sayici', default_params['max_a'], 2000, nothing)
cv2.createTrackbar('Temizleme', 'Hucre Sayici', default_params['temiz'], 10, nothing)

ALGO_NAMES = ['Sinir', 'Petek', 'Cellpose']

# =====================================================
# ALGORITMA 0: SINIR (Canny Edge)
# =====================================================
def algo_sinir(roi, param1, param2, min_area, max_area, temiz):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

    canny_low = max(10, param1 * 2)
    canny_high = max(30, param2 * 10)
    edges = cv2.Canny(blurred, canny_low, canny_high)

    kernel_dilate = np.ones((3, 3), np.uint8)
    edges_thick = cv2.dilate(edges, kernel_dilate, iterations=temiz)
    kernel_close = np.ones((5, 5), np.uint8)
    edges_closed = cv2.morphologyEx(edges_thick, cv2.MORPH_CLOSE, kernel_close)

    cell_mask = cv2.bitwise_not(edges_closed)
    kernel_open = np.ones((2, 2), np.uint8)
    cell_mask = cv2.morphologyEx(cell_mask, cv2.MORPH_OPEN, kernel_open)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cell_mask)

    result = roi.copy()
    count = 0

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            w_s = stats[i, cv2.CC_STAT_WIDTH]
            h_s = stats[i, cv2.CC_STAT_HEIGHT]
            aspect = max(w_s, h_s) / (min(w_s, h_s) + 1)
            if aspect < 4:
                count += 1
                cx, cy = int(centroids[i][0]), int(centroids[i][1])
                mask = (labels == i).astype(np.uint8) * 255
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    cv2.drawContours(result, contours, -1, (0, 255, 0), 1)
                cv2.circle(result, (cx, cy), 3, (0, 0, 255), -1)

    return cell_mask, result, count

# =====================================================
# ALGORITMA 1: PETEK (Bal Petegi)
# =====================================================
def algo_petek(roi, param1, param2, min_area, max_area, temiz):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

    block_size = param1 if param1 % 2 == 1 else param1 + 1
    block_size = max(3, block_size)
    c_value = max(1, param2)

    borders = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, block_size, c_value)

    kernel = np.ones((temiz, temiz), np.uint8)
    borders_thick = cv2.dilate(borders, kernel, iterations=1)
    cell_interiors = cv2.bitwise_not(borders_thick)
    cell_interiors = cv2.morphologyEx(cell_interiors, cv2.MORPH_OPEN, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cell_interiors)

    result = roi.copy()
    count = 0

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            w_s = stats[i, cv2.CC_STAT_WIDTH]
            h_s = stats[i, cv2.CC_STAT_HEIGHT]
            aspect = max(w_s, h_s) / (min(w_s, h_s) + 1)
            if aspect < 4:
                mask = (labels == i).astype(np.uint8) * 255
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    count += 1
                    cx, cy = int(centroids[i][0]), int(centroids[i][1])
                    hull = cv2.convexHull(contours[0])
                    cv2.drawContours(result, [hull], -1, (0, 255, 0), 1)
                    cv2.circle(result, (cx, cy), 3, (0, 0, 255), -1)

    return cell_interiors, result, count

# =====================================================
# ALGORITMA 2: CELLPOSE (Deep Learning)
# =====================================================
def algo_cellpose(roi, diameter, min_area, max_area, cellprob=-3.0, flow_th=0.8, verbose=True):
    """Deep learning tabanli hucre segmentasyonu

    Parametreler:
    - diameter: Tahmini hucre capi (piksel)
    - min_area: Minimum hucre alani
    - max_area: Maximum hucre alani
    - cellprob: Hucre olasilik esigi (-6 ile 6 arasi, dusuk=daha fazla hucre)
    - flow_th: Akis hata esigi (yuksek=daha toleransli)
    """
    model = load_cellpose()

    # Grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # Cellpose segmentasyonu - farkli boyutlu hucreler icin optimize
    diameter_used = max(10, diameter) if diameter > 0 else None  # None = otomatik
    masks, flows, styles = model.eval(
        gray,
        diameter=diameter_used,
        min_size=min_area,              # Kucuk hucreleri filtrele
        cellprob_threshold=cellprob,    # Dusuk = daha fazla hucre bul
        flow_threshold=flow_th,         # Yuksek = daha toleransli
        max_size_fraction=1.0           # Buyuk hucreleri silme!
    )

    # Sonuc goruntus
    result = roi.copy()
    count = 0

    # Her hucre icin
    num_cells = masks.max()

    # Binary mask olustur (gosterim icin)
    binary = np.zeros_like(gray)

    # Istatistikler
    areas = []
    rejected_large = 0

    for i in range(1, num_cells + 1):
        cell_mask = (masks == i).astype(np.uint8)
        area = np.sum(cell_mask)
        areas.append(area)

        # Sadece max_area filtresi (min_size cellpose tarafindan yapiliyor)
        if area <= max_area:
            count += 1
            binary[masks == i] = 255

            # Kontur bul ve ciz
            contours, _ = cv2.findContours(cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(result, contours, -1, (0, 255, 0), 1)

                # Merkez ve alan yazisi
                M = cv2.moments(contours[0])
                if M['m00'] > 0:
                    cx = int(M['m10'] / M['m00'])
                    cy = int(M['m01'] / M['m00'])
                    cv2.circle(result, (cx, cy), 3, (0, 0, 255), -1)
        else:
            rejected_large += 1

    # Detayli log
    if verbose and areas:
        print("\n" + "="*50)
        print("CELLPOSE ANALIZ RAPORU")
        print("="*50)
        print(f"Parametreler:")
        print(f"  - diameter: {diameter_used}")
        print(f"  - min_size: {min_area}")
        print(f"  - max_area: {max_area}")
        print(f"  - cellprob_threshold: {cellprob}")
        print(f"  - flow_threshold: {flow_th}")
        print("-"*50)
        print(f"Cellpose tespit etti: {num_cells} hucre")
        print(f"max_area filtresi sonrasi: {count} hucre")
        print(f"Reddedilen (cok buyuk): {rejected_large}")
        print("-"*50)
        print(f"Alan istatistikleri:")
        print(f"  - Min alan: {min(areas)} px")
        print(f"  - Max alan: {max(areas)} px")
        print(f"  - Ortalama: {sum(areas)//len(areas)} px")
        print("-"*50)

        # Alan dagilimi
        small = sum(1 for a in areas if a < 200)
        medium = sum(1 for a in areas if 200 <= a < 500)
        large = sum(1 for a in areas if 500 <= a < 1000)
        xlarge = sum(1 for a in areas if a >= 1000)
        print(f"Alan dagilimi:")
        print(f"  - Kucuk (<200px): {small}")
        print(f"  - Orta (200-500px): {medium}")
        print(f"  - Buyuk (500-1000px): {large}")
        print(f"  - Cok buyuk (>1000px): {xlarge}")
        print("="*50)

    return binary, result, count

# =====================================================
# ANA ISLEM
# =====================================================
def process_image(roi, algo, param1, param2, min_area, max_area, temiz):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    if algo == 0:
        binary, result, count = algo_sinir(roi, param1, param2, min_area, max_area, temiz)
    elif algo == 1:
        binary, result, count = algo_petek(roi, param1, param2, min_area, max_area, temiz)
    elif algo == 2:
        binary, result, count = algo_cellpose(roi, param1, min_area, max_area)
    else:
        binary, result, count = algo_petek(roi, param1, param2, min_area, max_area, temiz)

    return gray, binary, result, count

# =====================================================
# OPTIMIZASYON
# =====================================================
def optimize_parameters(roi, algo):
    print(f"\n{'='*50}")
    print(f"OPTIMIZASYON - {ALGO_NAMES[algo]}")
    print('='*50)

    if algo == 2:
        print("Cellpose icin diameter optimizasyonu...")
        best_count = 0
        best_diameter = 30

        for d in [15, 20, 25, 30, 35, 40, 50, 60]:
            print(f"  Diameter={d} deneniyor...")
            _, _, count = algo_cellpose(roi, d, 50, 2000, verbose=False)
            print(f"    -> {count} hucre")
            if count > best_count:
                best_count = count
                best_diameter = d

        print(f"\nEn iyi: diameter={best_diameter}, {best_count} hucre")
        return {'param1': best_diameter, 'param2': 3, 'min_a': 50, 'max_a': 2000, 'temiz': 2}, best_count

    best_count = 0
    best_params = None

    if algo == 0:
        param1_vals = [10, 20, 30, 40]
        param2_vals = [5, 10, 15, 20]
    else:
        param1_vals = [9, 13, 17, 21, 25]
        param2_vals = [2, 3, 4, 5, 6]

    min_vals = [90, 150, 250, 350]
    max_vals = [500, 700, 900, 1200]
    temiz_vals = [1, 2, 3]

    total = len(param1_vals) * len(param2_vals) * len(min_vals) * len(max_vals) * len(temiz_vals)
    print(f"[1/2] Kaba tarama: {total} kombinasyon...")

    for p1, p2, min_a, max_a, t in product(param1_vals, param2_vals, min_vals, max_vals, temiz_vals):
        if algo == 0:
            _, _, count = algo_sinir(roi, p1, p2, min_a, max_a, t)
        else:
            _, _, count = algo_petek(roi, p1, p2, min_a, max_a, t)

        if count > best_count:
            best_count = count
            best_params = {'param1': p1, 'param2': p2, 'min_a': min_a, 'max_a': max_a, 'temiz': t}

    if not best_params:
        return None, 0

    print(f"   Kaba sonuc: {best_count} hucre")
    print("[2/2] Hassas ayar...")

    b = best_params
    param1_fine = [max(3, b['param1']-2), b['param1'], b['param1']+2]
    param2_fine = [max(1, b['param2']-1), b['param2'], b['param2']+1]
    min_fine = [max(90, b['min_a']-50), b['min_a'], b['min_a']+50]
    max_fine = [b['max_a']-100, b['max_a'], b['max_a']+100]
    temiz_fine = [max(1, b['temiz']-1), b['temiz'], min(5, b['temiz']+1)]

    for p1, p2, min_a, max_a, t in product(param1_fine, param2_fine, min_fine, max_fine, temiz_fine):
        if algo == 0:
            _, _, count = algo_sinir(roi, p1, p2, min_a, max_a, t)
        else:
            _, _, count = algo_petek(roi, p1, p2, min_a, max_a, t)

        if count > best_count:
            best_count = count
            best_params = {'param1': p1, 'param2': p2, 'min_a': min_a, 'max_a': max_a, 'temiz': t}

    print(f"\n{'='*50}")
    print(f"SONUC: {best_count} hucre")
    print('='*50)

    return best_params, best_count

# =====================================================
# YARDIMCI
# =====================================================
def select_new_roi():
    global roi_img, DISPLAY_HEIGHT, DISPLAY_WIDTH, x, y, w, h

    cv2.destroyWindow('Hucre Sayici')
    roi_rect = cv2.selectROI("Alan Sec", img, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Alan Sec")

    x, y, w, h = roi_rect
    if w > 0 and h > 0:
        roi_img = img[y:y+h, x:x+w].copy()
        DISPLAY_HEIGHT = roi_img.shape[0]
        DISPLAY_WIDTH = roi_img.shape[1]

        cv2.namedWindow('Hucre Sayici', cv2.WINDOW_NORMAL)
        cv2.createTrackbar('Algoritma', 'Hucre Sayici', default_params['algo'], 2, nothing)
        cv2.createTrackbar('Ayar 1', 'Hucre Sayici', default_params['param1'], 100, nothing)
        cv2.createTrackbar('Ayar 2', 'Hucre Sayici', default_params['param2'], 20, nothing)
        cv2.createTrackbar('En Kucuk', 'Hucre Sayici', default_params['min_a'], 500, nothing)
        cv2.createTrackbar('En Buyuk', 'Hucre Sayici', default_params['max_a'], 2000, nothing)
        cv2.createTrackbar('Temizleme', 'Hucre Sayici', default_params['temiz'], 10, nothing)
        return True
    return False

def set_trackbar_values(params):
    cv2.setTrackbarPos('Ayar 1', 'Hucre Sayici', params['param1'])
    cv2.setTrackbarPos('Ayar 2', 'Hucre Sayici', params['param2'])
    cv2.setTrackbarPos('En Kucuk', 'Hucre Sayici', params['min_a'])
    cv2.setTrackbarPos('En Buyuk', 'Hucre Sayici', params['max_a'])
    cv2.setTrackbarPos('Temizleme', 'Hucre Sayici', params['temiz'])

# =====================================================
# ANA DONGU
# =====================================================
optimized = False
last_algo = -1

# Onbellekleme icin
cache = {
    'params': None,
    'gray': None,
    'binary': None,
    'result': None,
    'count': 0
}

while True:
    algo = cv2.getTrackbarPos('Algoritma', 'Hucre Sayici')
    param1 = cv2.getTrackbarPos('Ayar 1', 'Hucre Sayici')
    param2 = cv2.getTrackbarPos('Ayar 2', 'Hucre Sayici')
    min_area = max(50, cv2.getTrackbarPos('En Kucuk', 'Hucre Sayici'))
    max_area = cv2.getTrackbarPos('En Buyuk', 'Hucre Sayici')
    temiz = max(1, cv2.getTrackbarPos('Temizleme', 'Hucre Sayici'))

    # Algoritma degistiyse optimized'i sifirla
    if algo != last_algo:
        optimized = False
        last_algo = algo

    # Mevcut parametreler
    current_params = (algo, param1, param2, min_area, max_area, temiz)

    # Sadece parametreler degistiyse yeniden isle
    if current_params != cache['params']:
        print(f"Isleniyor... Algo={algo}, Param1={param1}")
        gray, binary, result, count = process_image(
            roi_img, algo, param1, param2, min_area, max_area, temiz
        )
        cache['params'] = current_params
        cache['gray'] = gray
        cache['binary'] = binary
        cache['result'] = result
        cache['count'] = count
    else:
        gray = cache['gray']
        binary = cache['binary']
        result = cache['result']
        count = cache['count']

    # Gosterim
    panel_width = max(200, DISPLAY_WIDTH)
    panel_height = max(150, DISPLAY_HEIGHT)

    gray_display = cv2.resize(gray, (panel_width, panel_height))
    binary_display = cv2.resize(binary, (panel_width, panel_height))
    result_display = cv2.resize(result, (panel_width, panel_height))

    gray_display = cv2.cvtColor(gray_display, cv2.COLOR_GRAY2BGR)
    binary_display = cv2.cvtColor(binary_display, cv2.COLOR_GRAY2BGR)

    combined = np.hstack([gray_display, binary_display, result_display])

    # Etiketler
    font = cv2.FONT_HERSHEY_SIMPLEX
    algo_name = ALGO_NAMES[algo]

    # Parametre aciklamalari
    if algo == 0:
        param_info = f'Canny:{param1*2}/{param2*10}'
    elif algo == 1:
        param_info = f'Blok:{param1} C:{param2}'
    else:
        param_info = f'Diameter:{param1}'

    cv2.putText(combined, 'Orijinal', (10, 25), font, 0.5, (0, 255, 255), 1)
    cv2.putText(combined, 'Segmentasyon', (panel_width + 10, 25), font, 0.5, (0, 255, 255), 1)

    color = (0, 255, 255) if optimized else (0, 255, 0)
    label = f'{count} hucre [{algo_name}]'
    cv2.putText(combined, label, (2*panel_width + 10, 25), font, 0.5, color, 2)

    # Alt bilgi
    info = f'{param_info} | Min:{min_area} Max:{max_area} | O:Opt S:Kaydet R:Alan Q:Cik'
    cv2.putText(combined, info, (10, panel_height - 10), font, 0.35, (200, 200, 200), 1)

    cv2.imshow('Hucre Sayici', combined)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q') or key == ord('Q'):
        break
    elif key == ord('o') or key == ord('O'):
        best_params, best_count = optimize_parameters(roi_img, algo)
        if best_params:
            set_trackbar_values(best_params)
            cache['params'] = None  # Onbellegi sifirla
            optimized = True
    elif key == ord('r') or key == ord('R'):
        optimized = False
        cache['params'] = None  # Onbellegi sifirla
        select_new_roi()
    elif key == ord('s') or key == ord('S'):
        cv2.imwrite('sonuc.png', result)
        img_with_roi = img.copy()
        cv2.rectangle(img_with_roi, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.imwrite('secilen_alan.png', img_with_roi)
        print(f"\nKaydedildi! {count} hucre ({algo_name})")

cv2.destroyAllWindows()
print(f"\nProgram kapandi. Son: {count} hucre")
