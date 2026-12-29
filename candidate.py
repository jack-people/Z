"""Generated PWSN head. Run from video_mvp with the recorded main commit."""
import torch
from lab.model import Stream

NODES = [['gate', 0, 3], ['add', 4, 1], ['product', 5, 2], ['product', 6, 2], ['diff', 7, 0]]


def build():
    return Stream(NODES)

# This is the forward function of build().evolved.
def forward(self, history, latent):
    getitem = history[(slice(None, None, None), slice(-1, None, None))]
    getitem_1 = history[(slice(None, None, None), slice(-2, -1, None))]
    sub = getitem - getitem_1;  getitem_1 = None
    mean = history.mean(1, keepdim = True);  history = None
    sub_1 = getitem - mean;  mean = None
    mul = sub * 10;  sub = None
    mul_1 = sub_1 * 5
    inputs_0 = getattr(self.inputs, "0")(mul);  mul = None
    tanh = inputs_0.tanh();  inputs_0 = None
    expand = tanh.expand(-1, 3, -1);  tanh = None
    inputs_1 = getattr(self.inputs, "1")(mul_1);  mul_1 = None
    tanh_1 = inputs_1.tanh();  inputs_1 = None
    expand_1 = tanh_1.expand(-1, 3, -1);  tanh_1 = None
    inputs_2 = getattr(self.inputs, "2")(latent);  latent = None
    tanh_2 = inputs_2.tanh();  inputs_2 = None
    expand_2 = tanh_2.expand(-1, 3, -1);  tanh_2 = None
    inputs_3 = getattr(self.inputs, "3")(getitem);  getitem = None
    tanh_3 = inputs_3.tanh();  inputs_3 = None
    expand_3 = tanh_3.expand(-1, 3, -1);  tanh_3 = None
    sigmoid = expand_3.sigmoid();  expand_3 = None
    mul_2 = expand * sigmoid;  sigmoid = None
    layers_0 = getattr(self.layers, "0")(mul_2);  mul_2 = None
    tanh_4 = layers_0.tanh();  layers_0 = None
    add = tanh_4 + expand_1;  tanh_4 = expand_1 = None
    layers_1 = getattr(self.layers, "1")(add);  add = None
    tanh_5 = layers_1.tanh();  layers_1 = None
    mul_3 = tanh_5 * expand_2;  tanh_5 = None
    layers_2 = getattr(self.layers, "2")(mul_3);  mul_3 = None
    tanh_6 = layers_2.tanh();  layers_2 = None
    mul_4 = tanh_6 * expand_2;  tanh_6 = expand_2 = None
    layers_3 = getattr(self.layers, "3")(mul_4);  mul_4 = None
    tanh_7 = layers_3.tanh();  layers_3 = None
    sub_2 = tanh_7 - expand;  tanh_7 = expand = None
    layers_4 = getattr(self.layers, "4")(sub_2);  sub_2 = None
    tanh_8 = layers_4.tanh();  layers_4 = None
    output = self.output(tanh_8);  tanh_8 = None
    tanh_9 = output.tanh();  output = None
    chunk = tanh_9.chunk(2, -1);  tanh_9 = None
    getitem_2 = chunk[0]
    getitem_3 = chunk[1];  chunk = None
    mul_5 = 0.008 * getitem_2;  getitem_2 = None
    mul_6 = 0.5 * getitem_3;  getitem_3 = None
    mul_7 = mul_6 * sub_1;  mul_6 = sub_1 = None
    sub_3 = mul_5 - mul_7;  mul_5 = mul_7 = None
    return sub_3
