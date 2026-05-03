import torch
import torch.nn as nn
from torchvision import models
import math

class PneumoniaModel(nn.Module):
    def __init__(self, model_name='resnet50', pretrained=True, freeze_backbone=False):
        super(PneumoniaModel, self).__init__()
        self.model_name = model_name
        
        # Calculate initial bias based on ~1.4% positive class prior
        # b = -log((1 - p) / p)
        pi = 0.014
        init_bias = -math.log((1 - pi) / pi)
        
        if model_name == 'resnet50':
            # Use 'weights' instead of 'pretrained' to avoid deprecation warnings in newer torchvision
            weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            self.base_model = models.resnet50(weights=weights)
            
            if freeze_backbone:
                for param in self.base_model.parameters():
                    param.requires_grad = False
                    
            num_ftrs = self.base_model.fc.in_features
            self.base_model.fc = nn.Linear(num_ftrs, 1)
            self.base_model.fc.bias.data.fill_(init_bias)
            
        elif model_name == 'densenet121':
            weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            self.base_model = models.densenet121(weights=weights)
            
            if freeze_backbone:
                for param in self.base_model.parameters():
                    param.requires_grad = False
                    
            num_ftrs = self.base_model.classifier.in_features
            self.base_model.classifier = nn.Linear(num_ftrs, 1)
            self.base_model.classifier.bias.data.fill_(init_bias)
            
        elif model_name == 'densenet169':
            weights = models.DenseNet169_Weights.IMAGENET1K_V1 if pretrained else None
            self.base_model = models.densenet169(weights=weights)
            
            if freeze_backbone:
                for param in self.base_model.parameters():
                    param.requires_grad = False
                    
            num_ftrs = self.base_model.classifier.in_features
            self.base_model.classifier = nn.Linear(num_ftrs, 1)
            self.base_model.classifier.bias.data.fill_(init_bias)
            
        else:
            raise ValueError(f"Model {model_name} not supported.")
            
    def forward(self, x):
        return self.base_model(x)

def get_model(model_name='resnet50', pretrained=True, freeze_backbone=False):
    return PneumoniaModel(model_name=model_name, pretrained=pretrained, freeze_backbone=freeze_backbone)

if __name__ == "__main__":
    # Test model creation
    model = get_model('resnet50')
    print(f"Created ResNet50 model. Number of parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Test forward pass with dummy data
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
