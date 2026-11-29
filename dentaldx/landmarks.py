"""Cephalometric landmark model: ResNet34 U-Net that outputs one heatmap per landmark."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, timm

# ISBI 2015 cephalometric challenge order (Wang et al., 2016)
LANDMARKS = ['Sella', 'Nasion', 'Orbitale', 'Porion', 'Point A (Subspinale)', 'Point B (Supramentale)',
             'Pogonion', 'Menton', 'Gnathion', 'Gonion', 'Lower incisor tip', 'Upper incisor tip',
             'Upper lip', 'Lower lip', 'Subnasale', 'Soft tissue pogonion', 'PNS', 'ANS', 'Articulare']
SHORT = ['S', 'N', 'Or', 'Po', 'A', 'B', 'Pog', 'Me', 'Gn', 'Go', 'L1', 'U1', 'UL', 'LL', 'Sn', "Pog'", 'PNS', 'ANS', 'Ar']
IN_H, IN_W = 448, 352          # network input (portrait, like a lateral ceph)
STRIDE = 2                     # heatmap resolution = input / 2

class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], 1))

class LandmarkNet(nn.Module):
    def __init__(self, n=len(LANDMARKS), encoder_weights=None):
        super().__init__()
        self.enc = timm.create_model('resnet34', features_only=True, pretrained=False)
        if encoder_weights:
            sd = torch.load(encoder_weights, map_location='cpu')
            self.enc.load_state_dict({k: v for k, v in sd.items() if not k.startswith('fc.')})
        c = self.enc.feature_info.channels()          # 64,64,128,256,512 at strides 2..32
        self.u4 = Up(c[4], c[3], 256); self.u3 = Up(256, c[2], 128)
        self.u2 = Up(128, c[1], 64);   self.u1 = Up(64, c[0], 32)
        self.out = nn.Conv2d(32, n, 1)
    def forward(self, x):
        f = self.enc(x)
        y = self.u4(f[4], f[3]); y = self.u3(y, f[2]); y = self.u2(y, f[1]); y = self.u1(y, f[0])
        return self.out(y)                              # (B, n, H/2, W/2)

def decode(hm: torch.Tensor):
    """Heatmaps (B,n,h,w) -> sub-pixel coordinates in input pixels (B,n,2) as (x, y), plus peak values."""
    B, n, h, w = hm.shape
    flat = hm.reshape(B, n, -1); peak, idx = flat.max(-1)
    ys, xs = (idx // w).float(), (idx % w).float()
    out = torch.zeros(B, n, 2)
    for b in range(B):
        for k in range(n):
            y0, x0 = int(ys[b, k]), int(xs[b, k])
            ya, yb, xa, xb = max(0, y0 - 2), min(h, y0 + 3), max(0, x0 - 2), min(w, x0 + 3)
            p = hm[b, k, ya:yb, xa:xb].clamp(min=0)
            if p.sum() > 0:
                gy, gx = torch.meshgrid(torch.arange(ya, yb).float(), torch.arange(xa, xb).float(), indexing='ij')
                out[b, k] = torch.stack([(p * gx).sum() / p.sum(), (p * gy).sum() / p.sum()])
            else:
                out[b, k] = torch.stack([xs[b, k], ys[b, k]])
    return (out + 0.5) * STRIDE - 0.5, peak

def preprocess(gray: np.ndarray):
    """Full-size grayscale uint8 image -> (tensor 1x3xHxW, scale_x, scale_y) mapping input px -> original px."""
    import cv2
    H, W = gray.shape
    img = cv2.resize(gray, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    img = cv2.createCLAHE(2.0, (8, 8)).apply(img)
    t = torch.from_numpy(img).float().div(255).sub(0.45).div(0.25)
    return t[None, None].repeat(1, 3, 1, 1), W / IN_W, H / IN_H

@torch.no_grad()
def predict(model, gray: np.ndarray, flip_tta=False):
    x, sx, sy = preprocess(gray)
    hm = model(x)
    pts, peak = decode(hm)
    pts = pts[0].numpy() * np.array([sx, sy])
    return pts, peak[0].numpy()


# ---------------- Stage 2: local refinement at higher resolution ----------------
R_SCALE = 0.5      # refinement works on the image downscaled by 2 (0.2 mm/px for 0.1 mm/px cephs)
R_SIZE = 96        # patch side in refinement pixels (19.2 mm on ISBI images)

class RefineNet(nn.Module):
    """Takes a patch centred on a coarse estimate and outputs one heatmap per landmark (use the landmark's channel)."""
    def __init__(self, n=len(LANDMARKS), encoder_weights=None):
        super().__init__()
        self.enc = timm.create_model('resnet34', features_only=True, pretrained=False, out_indices=(0, 1, 2, 3))
        if encoder_weights:
            sd = torch.load(encoder_weights, map_location='cpu')
            self.enc.load_state_dict({k: v for k, v in sd.items() if not k.startswith(('fc.', 'layer4.'))})
        c = self.enc.feature_info.channels()          # 64,64,128,256 at strides 2,4,8,16
        self.u3 = Up(c[3], c[2], 128); self.u2 = Up(128, c[1], 64); self.u1 = Up(64, c[0], 32)
        self.out = nn.Conv2d(32, n, 1)
    def forward(self, x):
        f = self.enc(x)
        y = self.u3(f[3], f[2]); y = self.u2(y, f[1]); y = self.u1(y, f[0])
        return self.out(y)                              # (B, n, S/2, S/2)

def crop_patch(img_r, cx, cy):
    """img_r: refinement-scale grayscale (float 0-1, CLAHE'd). Returns patch tensor (3,S,S) and its top-left corner."""
    x0, y0 = int(round(cx)) - R_SIZE // 2, int(round(cy)) - R_SIZE // 2
    H, W = img_r.shape
    patch = np.zeros((R_SIZE, R_SIZE), np.float32)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + R_SIZE), min(H, y0 + R_SIZE)
    if xb > xa and yb > ya: patch[ya - y0:yb - y0, xa - x0:xb - x0] = img_r[ya:yb, xa:xb]
    return torch.from_numpy((patch - 0.45) / 0.25)[None].repeat(3, 1, 1), x0, y0

def refine_image(gray):
    import cv2
    H, W = gray.shape
    r = cv2.resize(gray, (int(W * R_SCALE), int(H * R_SCALE)), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(2.0, (8, 8)).apply(r).astype(np.float32) / 255

@torch.no_grad()
def refine(rmodel, gray, pts, mm_per_px_scale=R_SCALE):
    """pts: (19,2) coarse points in original pixels -> refined points in original pixels."""
    img_r = refine_image(gray); out = pts.copy()
    xs, corners = [], []
    for k, (x, y) in enumerate(pts * R_SCALE):
        t, x0, y0 = crop_patch(img_r, x, y); xs.append(t); corners.append((x0, y0))
    hm = rmodel(torch.stack(xs))                       # (19, n, S/2, S/2)
    hm = hm[torch.arange(len(pts)), torch.arange(len(pts))][:, None]   # each patch -> its own landmark channel
    p, peak = decode(hm)
    for k in range(len(pts)):
        out[k] = (np.array(corners[k]) + p[k, 0].numpy()) / R_SCALE
    return out, peak[:, 0].numpy()
