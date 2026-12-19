import torch
from model import YourModelClass  # Import your model definition script/class

# 1. Instantiate the model architecture
model = YourModelClass()

# 2. Load weights from your .pt checkpoint
checkpoint = torch.load("checkpoints/grow24_best.pt", map_location="cpu")
state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
model.load_state_dict(state_dict)
model.eval()

# 3. Create dummy input matching your model's input shape/type
# (Adjust dimensions/type based on your model's expected input shape)
dummy_input = torch.randn(1, ...) 

# 4. Trace the model into TorchScript format
traced_model = torch.jit.trace(model, dummy_input)

# 5. Save as .ts
traced_model.save("checkpoints/grow24_best.ts")