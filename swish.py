

import tvm 

import relay from tvm 

def swish_function(x): 

return relay.multiply(x, relay.sigmoid(x)) # Swish = x * sigmoid(x) 

def create_swish_mlp(input_shape=(1, 128)): 

        data = relay.var("data", shape=data_shape, dtype="float32") 

w1 = relay.var("w1", shape=(128, 64), dtype="float32") 

w2 = relay.var("w2", shape=(64, 32), dtype="float32") 

dense1 = relay.nn.dense(data, weights1) 

swish1 = activation_swish(dense1) 

dense2 = relay.nn.dense(swish1, weights2) 

return relay.Function([data, w1, w2], dense2) 

