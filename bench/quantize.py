"""INT8 versions of both models, with the accuracy each one gives up and the speed it gains.

  python bench/quantize.py      # -> app/assets/*_int8.onnx and bench/out/int8.md
Calibration uses training images only; the comparisons use the same held-out tests as train/evaluate.py.
"""
import glob, importlib.util, json, os, random, sys, time
import cv2, numpy as np, onnxruntime as ort, torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, 'train')
from train import S, pairs, shrink_item
import caster

A = 'app/assets'


class Reader(CalibrationDataReader):
    def __init__(s, name, arrays): s.it = iter([{name: a[None]} for a in arrays])
    def get_next(s): return next(s.it, None)


def shadow_inputs(items):
    return [cv2.resize(cv2.cvtColor(cv2.imread(i[0]), cv2.COLOR_BGR2RGB), (S, S)).astype(np.float32).transpose(2, 0, 1) for i in items]


def quantize(name, inp, arrays):
    pre = f'bench/out/{name}_pre.onnx'
    quant_pre_process(f'{A}/{name}.onnx', pre)
    quantize_static(pre, f'{A}/{name}_int8.onnx', Reader(inp, arrays), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    os.remove(pre)


def session(path, threads=0):
    o = ort.SessionOptions(); o.intra_op_num_threads = threads
    return ort.InferenceSession(path, o, providers=['CPUExecutionProvider'])


def ber(sess, items):
    tp = tn = P = Nn = 0
    for im, m, _, _ in items:
        x = cv2.resize(cv2.cvtColor(cv2.imread(im), cv2.COLOR_BGR2RGB), (S, S)).astype(np.float32).transpose(2, 0, 1)[None]
        p = sess.run(None, {'img': x})[0][0, 0] > .5
        y = cv2.resize((cv2.imread(m, 0) > 127).astype(np.uint8), (S // 4, S // 4), interpolation=cv2.INTER_AREA) > 0
        tp += (p & y).sum(); tn += (~p & ~y).sum(); P += y.sum(); Nn += (~y).sum()
    return 100 * (1 - .5 * (tp / P + tn / Nn))


class OrtNet:  # lets caster.real_test() drive an ONNX model: it applies softmax, the model already did
    def __init__(s, sess): s.s = sess
    def __call__(s, x): return torch.from_numpy(np.log(s.s.run(None, {'crop': x.numpy()})[0] + 1e-9))


def speed(path, inp, shape, threads):
    s = session(path, threads); x = np.random.rand(*shape).astype(np.float32) * 255
    for _ in range(5): s.run(None, {inp: x})
    t = time.perf_counter()
    for _ in range(40): s.run(None, {inp: x})
    return (time.perf_counter() - t) / 40 * 1000


if __name__ == '__main__':
    os.makedirs('bench/out', exist_ok=True); random.seed(0)
    items = pairs('data')
    train = [shrink_item(i) for i in random.sample([i for i in items if 'test' not in i[0].lower() and i[1]], 300)]
    quantize('shadow', 'img', shadow_inputs(train))
    real = np.load(caster.REAL); idx = np.random.RandomState(0).choice(len(real['x']), 300, replace=False)
    quantize('caster', 'crop', [real['x'][i].astype(np.float32).transpose(2, 0, 1) for i in idx])

    rows = ['| | FP32 | INT8 |', '|---|---|---|']
    for name in ('sbu', 'visha', 'cvsd'):
        test = [i for i in items if (f'{os.sep}{name}' in i[0] or f'/{name}' in i[0]) and 'test' in i[0].lower()][::4]
        rows.append(f'| {name.upper()} shadow BER ({len(test)} images) | ' + ' | '.join(
            f'{ber(session(f"{A}/shadow{s}.onnx"), test):.2f}' for s in ('', '_int8')))
    base = os.path.dirname(glob.glob('data/castattached/**/Three_test_data.csv', recursive=True)[0])
    sp = importlib.util.spec_from_file_location('lab', 'bench/caster_real_labels.py'); lab = importlib.util.module_from_spec(sp); sp.loader.exec_module(lab)
    rt = json.load(open('bench/caster_real_items.json'))
    for s in ('', '_int8'):
        print('caster', s or 'fp32', flush=True); caster.real_test(OrtNet(session(f'{A}/caster{s}.onnx')), rt, lab.L, base)
    os.remove(f'{A}/caster_int8.onnx')  # 22 points worse than FP32 and already under 1 ms: not shipped
    for name, inp, shape in (('shadow', 'img', (1, 3, S, S)),):
        for th in (1, 4):
            rows.append(f'| {name} ms per frame, PC CPU, {th} thread{"s" if th > 1 else ""} | ' + ' | '.join(
                f'{speed(f"{A}/{name}{s}.onnx", inp, shape, th):.1f}' for s in ('', '_int8')))
        if name == 'shadow': rows.append(f'| {name} file size (MB) | ' + ' | '.join(f'{os.path.getsize(f"{A}/{name}{s}.onnx") / 1e6:.1f}' for s in ('', '_int8')))
    open('bench/out/int8.md', 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))
