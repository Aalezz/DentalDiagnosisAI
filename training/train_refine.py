import os, sys, time, json, csv, random, numpy as np, torch, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); torch.set_num_threads(2)
from dentaldx.landmarks import *
D = os.environ.get('CEPH_DATA', 'data/isbi2015')  # contains cepha400/cepha400/*.jpg and the *_senior.csv files
ann = {}
for f in ['train_senior.csv', 'test1_senior.csv', 'test2_senior.csv']:
    for r in csv.DictReader(open(f'{D}/{f}')):
        ann[r['image_path']] = np.array([[float(r[f'{i}_x']), float(r[f'{i}_y'])] for i in range(1, 20)])
split = json.load(open('outputs/ceph_split.json'))
imgs = {i: (refine_image(cv2.imread(f'{D}/cepha400/cepha400/{i}', cv2.IMREAD_GRAYSCALE)) * 255).astype(np.uint8)
        for i in split['train'] + split['val']}
print('loaded', flush=True)
S2 = R_SIZE // 2; gy, gx = np.mgrid[0:S2, 0:S2].astype(np.float32)
def sample(i, k):
    img = imgs[i].astype(np.float32) / 255; gt = ann[i][k] * R_SCALE
    j = np.clip(np.random.randn(2) * 7, -22, 22)                   # coarse error ~1.4 mm sd, max 4.4 mm
    t, x0, y0 = crop_patch(img, gt[0] + j[0], gt[1] + j[1])
    if random.random() < 0.8:
        t = t * random.uniform(0.85, 1.2) + random.uniform(-0.3, 0.3)
    p = (gt - np.array([x0, y0]) + 0.5) / 2 - 0.5
    h = np.exp(-((gx - p[0]) ** 2 + (gy - p[1]) ** 2) / (2 * 1.5 ** 2))
    return t, torch.from_numpy(h).float(), k
model = RefineNet(encoder_weights='pretrained/resnet34-43635321.pth')
EP = int(sys.argv[1]); pairs = [(i, k) for i in split['train'] for k in range(19)]; BS = 64
opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EP * (len(pairs) // BS + 1), pct_start=0.1)
coarse = LandmarkNet(); coarse.load_state_dict(torch.load('outputs/ceph_best.pt')); coarse.eval()
def evaluate(names):
    model.eval(); e0, e1 = [], []
    for i in names:
        g = cv2.imread(f'{D}/cepha400/cepha400/{i}', cv2.IMREAD_GRAYSCALE)
        p0, _ = predict(coarse, g); p1, _ = refine(model, g, p0)
        e0.append(np.linalg.norm(p0 - ann[i], axis=1) * 0.1); e1.append(np.linalg.norm(p1 - ann[i], axis=1) * 0.1)
    model.train(); return np.array(e0), np.array(e1)
best = 1e9
for ep in range(EP):
    t = time.time(); random.shuffle(pairs); L = 0
    for b in range(0, len(pairs), BS):
        xs, hs, ks = zip(*[sample(i, k) for i, k in pairs[b:b + BS]])
        out = model(torch.stack(xs)); out = out[torch.arange(len(ks)), torch.tensor(ks)]
        tgt = torch.stack(hs); loss = (((out - tgt) ** 2) * (1 + 9 * tgt)).mean() * 100
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); L += loss.item()
    e0, e1 = evaluate(split['val'])
    if e1.mean() < best: best = e1.mean(); torch.save(model.state_dict(), 'outputs/refine_best.pt')
    print(f'ep {ep+1}/{EP} loss {L:.1f} val coarse {e0.mean():.2f}mm refined {e1.mean():.2f}mm SDR2 {(e1<2).mean()*100:.1f}% {time.time()-t:.0f}s', flush=True)
