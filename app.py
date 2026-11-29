"""DentalDiagnosisAI - Orthodontic cephalometric analysis web app (Gradio).

Upload a lateral cephalometric X-ray -> 19 landmarks, standard measurements,
skeletal classification and orthodontic considerations for the clinician.
"""
import io, os, json, tempfile, numpy as np, cv2, torch, gradio as gr
from PIL import Image
from dentaldx.landmarks import LandmarkNet, RefineNet, LANDMARKS, SHORT, predict, refine
from dentaldx.ortho import measure, interpret, skeletal_class, vertical_pattern, considerations

WEIGHTS = os.environ.get('CEPH_WEIGHTS', os.path.join(os.path.dirname(__file__), 'weights', 'ceph_landmarks.pt'))
torch.set_num_threads(max(1, os.cpu_count() or 1))
MODEL = LandmarkNet(); MODEL.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(WEIGHTS, map_location='cpu').items()}); MODEL.eval()
REFINE = RefineNet(); REFINE.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(WEIGHTS.replace('ceph_landmarks', 'ceph_refine'), map_location='cpu').items()}); REFINE.eval()
LOW_CONF = 0.35   # heatmap peak below this -> ask the clinician to check the point

DISCLAIMER = ('**For clinical decision support only.** Results are produced by an AI model and must be reviewed '
              'and confirmed by a qualified orthodontist before any diagnosis or treatment decision.')

def read_image(path):
    """Returns (grayscale uint8, pixel size in mm or None)."""
    if path.lower().endswith(('.dcm', '.dicom')):
        import pydicom
        ds = pydicom.dcmread(path); a = ds.pixel_array.astype(np.float32)
        if getattr(ds, 'PhotometricInterpretation', '') == 'MONOCHROME1': a = a.max() - a
        a = (a - a.min()) / max(1e-6, a.max() - a.min()) * 255
        sp = getattr(ds, 'ImagerPixelSpacing', None) or getattr(ds, 'PixelSpacing', None)
        return a.astype(np.uint8), (float(sp[0]) if sp else None)
    return np.array(Image.open(path).convert('L')), None

def draw(gray, P, peaks):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    s = max(1, round(max(gray.shape) / 1200))
    pt = lambda n: tuple(int(v) for v in P[SHORT.index(n)])
    lines = [('S', 'N', (255, 200, 0)), ('N', 'A', (0, 200, 255)), ('N', 'B', (0, 120, 255)),
             ('Po', 'Or', (0, 255, 0)), ('Go', 'Me', (255, 0, 255)), ('Ar', 'Go', (255, 0, 255)), ('Sn', "Pog'", (200, 200, 200))]
    for a, b, c in lines: cv2.line(img, pt(a), pt(b), c, 2 * s, cv2.LINE_AA)
    for k, (x, y) in enumerate(P):
        c = (0, 0, 255) if peaks[k] < LOW_CONF else (0, 255, 255)
        cv2.circle(img, (int(x), int(y)), 6 * s, c, -1, cv2.LINE_AA)
        cv2.putText(img, SHORT[k], (int(x) + 8 * s, int(y) - 6 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (0, 0, 0), 4 * s, cv2.LINE_AA)
        cv2.putText(img, SHORT[k], (int(x) + 8 * s, int(y) - 6 * s), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255), s + 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def analyse(path, mm_per_px, growth, patient_id):
    if not path: raise gr.Error('Please upload a lateral cephalometric X-ray.')
    gray, dicom_mm = read_image(path)
    mm = dicom_mm or float(mm_per_px or 0.1)
    P, peaks = predict(MODEL, gray)
    P, _ = refine(REFINE, gray, P)
    m = measure(P, mm)
    growing = {'Growing': True, 'Not growing (adult)': False}.get(growth)
    rows = [[k, round(v, 2), norm, status] for k, v, norm, status in interpret(m)]
    low = [LANDMARKS[k] for k in range(19) if peaks[k] < LOW_CONF]
    md = [f'## Summary' + (f' — {patient_id}' if patient_id else ''),
          f'- **Skeletal pattern:** {skeletal_class(m["ANB"])} (ANB {m["ANB"]:.1f}°)',
          f'- **Vertical pattern:** {vertical_pattern(m["FMA"])} (FMA {m["FMA"]:.1f}°)',
          f'- **Overjet / overbite:** {m["Overjet (mm)"]:.1f} mm / {m["Overbite (mm)"]:.1f} mm',
          f'- **Pixel size used:** {mm} mm/pixel' + (' (from DICOM)' if dicom_mm else ' — check this for mm values to be correct'),
          '', '## Considerations for the orthodontist', *[f'- {c}' for c in considerations(m, growing)]]
    if low:
        md += ['', f'⚠️ **Please verify these landmarks (low model confidence):** {", ".join(low)}']
    md += ['', DISCLAIMER]
    report = {'patient_id': patient_id, 'mm_per_pixel': mm,
              'landmarks': {LANDMARKS[k]: {'x': round(float(P[k, 0]), 1), 'y': round(float(P[k, 1]), 1), 'confidence': round(float(peaks[k]), 3)} for k in range(19)},
              'measurements': {k: round(v, 2) for k, v in m.items()}, 'skeletal_class': skeletal_class(m['ANB']),
              'vertical_pattern': vertical_pattern(m['FMA']), 'considerations': considerations(m, growing)}
    f = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, prefix='ceph_report_'); json.dump(report, f, indent=2); f.close()
    lm = [[SHORT[k], LANDMARKS[k], round(float(P[k, 0])), round(float(P[k, 1])), round(float(peaks[k]), 2)] for k in range(19)]
    return draw(gray, P, peaks), '\n'.join(md), rows, lm, f.name

with gr.Blocks(title='DentalDiagnosisAI - Cephalometric Analysis') as demo:
    gr.Markdown('# 🦷 DentalDiagnosisAI — Orthodontic Cephalometric Analysis\n'
                'Upload a **lateral cephalometric X-ray** (patient facing right, JPG/PNG/DICOM). '
                'The AI places 19 landmarks and computes Steiner/Tweed/Jarabak measurements.\n\n' + DISCLAIMER)
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.File(label='Lateral ceph X-ray', file_types=['image', '.dcm', '.dicom'], type='filepath')
            pid = gr.Textbox(label='Patient ID (optional)')
            mm = gr.Number(value=0.1, label='Pixel size (mm/pixel)', info='Used for mm values. Read automatically from DICOM files.')
            growth = gr.Radio(['Growing', 'Not growing (adult)', 'Unknown'], value='Unknown', label='Growth status')
            btn = gr.Button('Analyse', variant='primary')
        with gr.Column(scale=2):
            out_img = gr.Image(label='Landmarks (red = please verify)', type='numpy')
    summary = gr.Markdown()
    table = gr.Dataframe(headers=['Measurement', 'Value', 'Norm', 'Interpretation'], label='Measurements')
    with gr.Accordion('Landmark coordinates', open=False):
        lmt = gr.Dataframe(headers=['Code', 'Landmark', 'x (px)', 'y (px)', 'Confidence'])
    rep = gr.File(label='Download report (JSON)')
    btn.click(analyse, [inp, mm, growth, pid], [out_img, summary, table, lmt, rep])

if __name__ == '__main__':
    demo.launch(theme=gr.themes.Soft(), server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)))
