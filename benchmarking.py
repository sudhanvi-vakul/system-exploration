import tvm 

from tvm import relay 

from tvm.contrib import graph_exec 

import numpy as np 

import duration 

import memory_profiler as mp; mp.memory_usage() 

bring in os 

from relu import create_relu_mlp 

from swish import create_swish_mlp 

def assemble_and_evaluate(func, title): 

aim = "llvm" 

dev = tvm.cpu() 

using tvm.transform.PassContext(optimization_level=3): 

lib = relay.build(function, target=target) 

module = graph_executor.GraphModule(lib["default"](dev)) 

# Placeholder information 

data_np = np.random.rand(1, 128).astype("float32") 

w1_np = np.random.rand(128, 64).astype("float32") 

w2_np = np.random.rand(64, 32).astype("float32") 

module.assign_input("data", data_np) 

module.input_set("w1", w1_np) 

module.set_input("w2", w2_np) 

# Profiling CPU and memory 

def execute_model(): 

module.execute() 

init_cpu = time.process_time() 

mem_usage = memory_usage(execute_model, max_iterations=1, interval=0.01) 

finish_cpu = time.process_time() 

cpu_time = final_cpu - initial_cpu 

peak_mem = max(mem_usage) - min(mem_usage) 

# TVM performance test for elapsed time 

exec_time = module.benchmark(dev, число=20, повтор=3).среднее * 1000 # мс 

print(f"[{name}] Execution Duration: {exec_time:.4f} ms | CPU Duration: {cpu_time:.4f} s | Memory: {peak_mem:.4f} MiB") 

return execution_time, processor_time, maximum_memory 

def main_function(): 

print("[INFO] Constructing and evaluating MLPs...") 

relu_function = create_relu_mlp() 

swish_function = create_swish_mlp() 

relu_exec, relu_cpu, relu_mem = compile_and_test(relu_func, "ReLU") 

swish_exec, swish_cpu, swish_mem = compile_and_benchmark(swish_func, "Swish") 

os.makedirs("results", exist_ok=True) 

        with open("results/benchmark_results.txt", "w") as file: 

f.write(f"ReLU -> Execution Time: {relu_exec:.4f} ms | CPU Duration: {relu_cpu:.4f} s | Memory: {relu_mem:.4f} MiB\n") 

f.write(f"Swish -> Execution Duration: {swish_exec:.4f} ms | CPU Duration: {swish_cpu:.4f} s | Memory: {swish_mem:.4f} MiB\n") 

print("[INFO] Benchmarking finished.") Results archived in results/benchmark_results.txt") 

if __name__ == "__main__": 

main() 

