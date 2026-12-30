# Optional NVIDIA path

Skip this guide on Intel-only systems. CPU installation includes no required TensorRT package.

1. On an NVIDIA machine create a separate Python 3.12 environment. Install a compatible NVIDIA driver and the paired CUDA torch and torchvision wheels selected for that machine. Install backend requirements in that environment and verify that python -c "import torch; print(torch.cuda.is_available())" prints True.
2. Launch the backend from this environment. Select cuda to use GPU 0. Test a short clip before attempting export.
3. For engine mode install a compatible TensorRT runtime with Python bindings, CUDA libraries and ONNX export dependencies for that platform. Confirm that import tensorrt succeeds. Check compatibility with the installed driver and Ultralytics release.
4. From backend run the following on the target GPU.

```powershell
python export_engine.py --model yolo11n --size 416
```

The resulting models/yolo11n-416.engine uses fixed input dimensions and batch size one. Select engine, yolo11n and 416. Re-export for other sizes, GPU architectures or runtime changes. Only use trusted engine files. If GPU discovery or engine initialization fails, the service switches to CPU and reports a warning. Runtime failures after initialization may require restarting in CPU mode. Compare the actual device and timing for each run. No NVIDIA speedup is assumed.
