import torch

def reproduce():
    file_path = "debug_data_matmul_2.pt"
    if not torch.cuda.is_available():
        device = torch.device("cpu")
        print("Running on CPU...")
    else:
        device = torch.device("cuda")
        print(f"Running on GPU: {torch.cuda.get_device_name(0)}")

    data = torch.load(file_path)
    
    # 加载并检查数据
    weights = data['attn_weights'].to(device)
    values = data['v'].to(device)

    print(f"Loaded Attn Weights: {weights.shape}, Stride: {weights.stride()}")
    print(f"Loaded Value States: {values.shape}, Stride: {values.stride()}")

    try:
        # 复现 Matmul
        # print("\nAttempting torch.matmul...")
        # # 强制执行以触发 CUDA Error
        # output = torch.matmul(weights.contiguous(), values.contiguous())
        # torch.cuda.synchronize() 
        # print("✅ torch.matmul executed successfully.")
        
        # 复现 Einsum (作为备选方案)
        print("\nAttempting torch.einsum alternative...")
        # b: batch, h: head, q: query_len, k: key_len, d: head_dim
        # attn_weights is bhqk, values is bhkd (or bhvd)
        output_einsum = torch.einsum('bhqk, bhkd -> bhqd', weights, values)
        torch.cuda.synchronize()
        print("✅ torch.einsum executed successfully.")

        if torch.allclose(output, output_einsum, atol=1e-3):
            print("\nResults match between matmul and einsum.")

    except Exception as e:
        print(f"\n❌ CRASH DETECTED:")
        print(f"Error Type: {type(e).__name__}")
        print(f"Message: {str(e)}")

if __name__ == "__main__":
    reproduce()

