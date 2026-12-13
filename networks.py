"""Local DirectML / CPU inference. Build L2CS-Net from numeric tensors, without pickle."""
from pathlib import Path
import hashlib
import numpy as np
import os
import sys
import warnings

ROOT = Path(__file__).resolve().parent
ACCELERATOR = Path(sys.prefix) / 'dml'
if ACCELERATOR.is_dir() and os.getenv('DRIVERLAB_DEVICE','auto').lower() != 'cpu':
    sys.path.insert(0,str(ACCELERATOR))
try:
    import onnxruntime as ort
except (ImportError, OSError):
    if str(ACCELERATOR) not in sys.path:
        raise
    sys.path.remove(str(ACCELERATOR))
    import onnxruntime as ort
PHONE_MODELS = {'n':'yolo11n.onnx', 's':'yolo11s_640.onnx', 'm':'yolo11m_640.onnx'}
WEIGHTS = {
    'open_closed_eye.onnx': '4daa100034482525a26c9afb9297c16580a531189e66e3d2b2ac7d32becfd593',
    'yolo11s_640.onnx': '20a6bd8ba7c291e688a48233e35584284bff04decdd077193e5f60d2b7dd6f39',
    'yolo11m_640.onnx': '559addb423c62f9c449aeb08e0ec4ffc23b43a0f50d0b3275108acdd6e00c893',
    'gaze.safetensors': '75405bdc01f7086b3887280fe50c28a14bc62463a53fa749781e4a3cf98eca0e',
    'yolo11n.onnx': '7d8fd1717d9d5bbab6986cd134afb620649c7a394303d55b1e09fc00804cc5c1'
}


def weights(name):
    data = (ROOT / 'models' / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != WEIGHTS[name]:
        raise ValueError(f'Неверная контрольная сумма {name}')
    return data


def session(blob):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
    if 'DmlExecutionProvider' in ort.get_available_providers() and os.getenv('DRIVERLAB_DEVICE','auto').lower()!='cpu':
        opts.enable_mem_pattern=False
        opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            return ort.InferenceSession(blob,sess_options=opts,providers=['DmlExecutionProvider','CPUExecutionProvider'])
        except Exception as exc:
            warnings.warn(f'DirectML unavailable, using CPU: {exc}')
    return ort.InferenceSession(blob, sess_options=opts, providers=['CPUExecutionProvider'])


def phone_network(size):
    return session(weights(PHONE_MODELS[size]))


def eye_network():
    # Single tiny 32x32 crop per call. Avoid GPU transfers and spinning.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(weights('open_closed_eye.onnx'), sess_options=opts,
                                providers=['CPUExecutionProvider'])


def gaze_network(size=224):
    if size not in (224,448):
        raise ValueError('Ожидается размер 224 или 448.')
    from onnx import helper as h, numpy_helper, TensorProto, checker
    from safetensors.numpy import load
    tensors = load(weights('gaze.safetensors'))
    nodes, initializers = [], []

    def op(kind, *inputs, **attrs):
        out = 'v' + str(len(nodes))
        nodes.append(h.make_node(kind, inputs, [out], **attrs))
        return out

    def params(prefix, keys):
        names = [prefix + '.' + key for key in keys.split()]
        initializers.extend(numpy_helper.from_array(tensors[n], n) for n in names)
        return names

    def block(x, conv, bn, stride=1, activate=True):
        pad = tensors[conv + '.weight'].shape[-1] // 2
        x = op('Conv', x, *params(conv, 'weight'), strides=[stride]*2, pads=[pad]*4)
        x = op('BatchNormalization', x, *params(bn, 'weight bias running_mean running_var'))
        return op('Relu', x) if activate else x

    x = block('rgb', 'conv1', 'bn1', 2)
    x = op('MaxPool', x, kernel_shape=[3,3], pads=[1]*4, strides=[2,2])
    for layer, count in enumerate([3,4,6,3], 1):
        for i in range(count):
            base = f'layer{layer}.{i}.'
            stride = 2 if layer > 1 and i == 0 else 1
            residual = x
            if i == 0:
                residual = block(x, base+'downsample.0', base+'downsample.1', stride, False)
            x = block(x, base+'conv1', base+'bn1')
            x = block(x, base+'conv2', base+'bn2', stride)
            x = block(x, base+'conv3', base+'bn3', 1, False)
            x = op('Relu', op('Add', x, residual))
    x = op('Flatten', op('GlobalAveragePool', x))
    outputs = []
    for axis in ['yaw', 'pitch']:
        y = op('Gemm', x, *params('fc_'+axis+'_gaze', 'weight bias'), transB=1)
        outputs.append(h.make_tensor_value_info(op('Softmax', y, axis=1), TensorProto.FLOAT, [1,90]))
    image = h.make_tensor_value_info('rgb', TensorProto.FLOAT, [1,3,size,size])
    graph = h.make_graph(nodes, 'L2CS-Gaze360', [image], outputs, initializer=initializers)
    model = h.make_model(graph, opset_imports=[h.make_opsetid('', 17)])
    checker.check_model(model)
    return session(model.SerializeToString())


def load_models():
    return gaze_network(), phone_network('n')
