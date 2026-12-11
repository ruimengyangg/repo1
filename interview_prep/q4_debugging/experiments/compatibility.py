"""Create tiny ONNX graphs in memory with installed PyTorch and import via OpenCV."""
import cv2
import numpy as np
import torch

x = np.array([[-2.,0.,1.5]],dtype=np.float32)
def graph_bytes(custom):
    graph = torch._C.Graph()
    value = graph.addInput("x")
    tensor_type = torch._C.TensorType.create_from_tensor(torch.from_numpy(x))
    value.setType(tensor_type)
    node = graph.create("demo::Square" if custom else "onnx::Mul", [value] if custom else [value,value])
    graph.appendNode(node)
    node.output().setType(tensor_type).setDebugName("y")
    graph.registerOutput(node.output())
    return graph._export_onnx({},13,{},False,torch._C._onnx.OperatorExportTypes.ONNX,
                              True,False,{"demo":1} if custom else {},True)[0]

try:
    cv2.dnn.readNetFromONNX(np.frombuffer(graph_bytes(True),dtype=np.uint8))
except cv2.error as error:
    assert 'Square' in str(error),error
    print('demo::Square import rejected:',next(line.strip() for line in str(error).splitlines() if 'Square' in line))
else:
    raise AssertionError('expected an unregistered custom layer')
net = cv2.dnn.readNetFromONNX(np.frombuffer(graph_bytes(False),dtype=np.uint8))
net.setInput(x)
actual = net.forward()
np.testing.assert_array_equal(actual,torch.square(torch.from_numpy(x)).numpy())
print('Mul imported; output',actual.tolist(),'matches torch.square')
