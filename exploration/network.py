import torch
import torch.nn as nn

def build_mlp(input_dim, hidden_dims, output_dim, init_method='xavier', trainable=True):
  layers = []
  dims = [input_dim] + list(hidden_dims)
  for i in range(len(dims) - 1):
    layers.append(nn.Linear(dims[i], dims[i + 1]))
    layers.append(nn.LayerNorm(dims[i + 1]))
    layers.append(nn.ReLU())
  layers.append(nn.Linear(dims[-1], output_dim))
  model = nn.Sequential(*layers)
  init_weights(model, init_method)
  if not trainable:
    for param in model.parameters():
      param.requires_grad = False
  return model

def init_weights(model, method: str = 'xavier'):
    if method not in ['xavier', 'kaiming']:
        raise ValueError("Method must be 'xavier' or 'kaiming'")
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if method == 'xavier':
                torch.nn.init.xavier_uniform_(m.weight)
            elif method == 'kaiming':
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            else:
                raise ValueError(f"Unknown initialization method: {method}")
            m.bias.data.fill_(0.01)

