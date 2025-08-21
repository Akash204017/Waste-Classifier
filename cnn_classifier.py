import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os

class WasteClassifier(nn.Module):
    def __init__(self, num_classes=6):  # Default to 6 classes
        super(WasteClassifier, self).__init__()
        # Use MobileNetV2 as the base model
        self.base_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        
        # Freeze the base model parameters initially
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        # Replace the classifier head with a more flexible architecture
        self.base_model.classifier[1] = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(self.base_model.last_channel, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.base_model(x)
    
    def unfreeze_layers(self, num_layers=10):
        """Unfreeze the last few layers for fine-tuning"""
        for param in list(self.base_model.parameters())[-num_layers:]:
            param.requires_grad = True
            
    def get_transform(self, train=True):
        """Get the appropriate transforms for training or validation"""
        if train:
            return transforms.Compose([
                transforms.Resize((224, 224)),  # Standard size for MobileNetV2
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
                transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                  std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                  std=[0.229, 0.224, 0.225])
            ])

class CNNWasteClassifier:
    def __init__(self, model_path='waste_cnn.pt', device=None):
        self.device = device or torch.device('cpu')
        
        # List of allowed waste categories
        self.allowed_categories = ['plastic', 'paper', 'organic', 'foodpackaging', 'glass', 'teabag']
        
        try:
            # Try to load the saved model state with classes
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint and 'classes' in checkpoint:
                # Initialize model with the correct number of classes from saved model
                self.model = WasteClassifier(num_classes=len(checkpoint['classes']))
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.classes = checkpoint['classes']
                
                # Verify all classes are in allowed categories
                for cls in self.classes:
                    if cls not in self.allowed_categories:
                        print(f"Warning: Found unsupported category '{cls}' in model")
            else:
                # Fallback to default 6 classes if model doesn't have class info
                self.model = WasteClassifier(num_classes=6)
                self.model.load_state_dict(checkpoint)
                self.classes = self.allowed_categories
                
        except Exception as e:
            print(f"Error loading model: {e}")
            # Create new model if loading fails
            self.model = WasteClassifier(num_classes=6)
            self.classes = self.allowed_categories
            
        # Set model to evaluation mode and move to device
        self.model.eval().to(self.device)
        
        # Get the transforms for inference
        self.tfms = self.model.get_transform(train=False)

    def classify(self, image: Image.Image):
        """Classify a single image"""
        img = self.tfms(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(img)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        
        # Get top 3 predictions (or fewer if we have fewer classes)
        num_predictions = min(3, len(self.classes))
        top_indices = probs.argsort()[-num_predictions:][::-1]
        predictions = []
        
        for idx in top_indices:
            predictions.append({
                'type': self.classes[idx],
                'confidence': float(probs[idx])
            })
        
        return predictions

    def get_class_info(self, class_name):
        """Get information about a specific waste class"""
        waste_info = {
            'plastic': {
                'recycling_steps': [
                    'Clean and dry the plastic item',
                    'Remove any labels or caps',
                    'Check the recycling number',
                    'Place in appropriate recycling bin'
                ],
                'environmental_impact': {
                    'decomposition_time': '450 years',
                    'recyclability': 'High',
                    'energy_saved': '75%'
                },
                'conservation_metrics': {
                    'energy_per_kg': '85 kWh',
                    'water_per_kg': '180 liters',
                    'co2_per_kg': '2.5 kg',
                    'avg_weight': {
                        'bottle': 0.025,
                        'bag': 0.01,
                        'container': 0.05,
                        'default': 0.03
                    }
                }
            },
            
            'paper': {
                'recycling_steps': [
                    'Remove any non-paper items',
                    'Flatten cardboard boxes',
                    'Keep paper dry and clean',
                    'Place in paper recycling bin'
                ],
                'environmental_impact': {
                    'decomposition_time': '2-6 weeks',
                    'recyclability': 'Very High',
                    'energy_saved': '65%'
                },
                'conservation_metrics': {
                    'energy_per_kg': '4 kWh',
                    'water_per_kg': '50 liters',
                    'co2_per_kg': '1.1 kg',
                    'avg_weight': {
                        'newspaper': 0.2,
                        'cardboard': 0.25,
                        'office_paper': 0.075,
                        'default': 0.1
                    }
                }
            },
            'organic': {
                'recycling_steps': [
                    'Separate from other waste',
                    'Compost at home if possible',
                    'Use municipal composting if available',
                    'Avoid mixing with non-organic waste'
                ],
                'environmental_impact': {
                    'decomposition_time': '2-4 weeks',
                    'recyclability': '100%',
                    'energy_saved': '90%'
                },
                'conservation_metrics': {
                    'energy_per_kg': '0.8 kWh',
                    'water_per_kg': '5 liters',
                    'co2_per_kg': '0.5 kg',
                    'avg_weight': {
                        'food_scraps': 0.2,
                        'leaves': 0.05,
                        'garden_waste': 0.5,
                        'default': 0.25
                    }
                }
            },
            'foodpackaging': {
                'recycling_steps': [
                    'Rinse food residue from packaging',
                    'Separate different materials (plastic, paper, foil)',
                    'Check local recycling guidelines',
                    'Place in appropriate recycling bins'
                ],
                'environmental_impact': {
                    'decomposition_time': '100+ years',
                    'recyclability': 'Medium',
                    'energy_saved': '60%'
                },
                'conservation_metrics': {
                    'energy_per_kg': '65 kWh',
                    'water_per_kg': '160 liters',
                    'co2_per_kg': '2.2 kg',
                    'avg_weight': {
                        'takeout_container': 0.03,
                        'fast_food_package': 0.025,
                        'wrapper': 0.01,
                        'default': 0.02
                    }
                }
            },
            'glass': {
                'recycling_steps': [
                    'Rinse glass containers',
                    'Remove caps and lids',
                    'Separate by color if required',
                    'Place in glass recycling bin'
                ],
                'environmental_impact': {
                    'decomposition_time': '1 million+ years',
                    'recyclability': 'High',
                    'energy_saved': '30%'
                },
                'conservation_metrics': {
                    'energy_per_kg': '4.5 kWh',
                    'water_per_kg': '40 liters',
                    'co2_per_kg': '0.9 kg',
                    'avg_weight': {
                        'bottle': 0.3,
                        'jar': 0.2,
                        'cup': 0.15,
                        'default': 0.25
                    }
                }
            },
            'teabag': {
                'recycling_steps': [
                    'Empty used tea leaves into compost',
                    'Check if the teabag is compostable',
                    'Remove any staples or tags',
                    'Place compostable teabags in food waste'
                ],
                'environmental_impact': {
                    'decomposition_time': '6 months',
                    'recyclability': 'Medium',
                    'energy_saved': '50%'
                },
                'conservation_metrics': {
                    'energy_per_kg': '1.2 kWh',
                    'water_per_kg': '15 liters',
                    'co2_per_kg': '0.4 kg',
                    'avg_weight': {
                        'teabag': 0.003,
                        'tea_waste': 0.005,
                        'packaging': 0.01,
                        'default': 0.005
                    }
                }
            }
        }
        
        # Return generic info if category not recognized
        if class_name not in waste_info:
            return {
                'recycling_steps': ['Check local recycling guidelines for this type of waste'],
                'environmental_impact': {
                    'decomposition_time': 'Varies',
                    'recyclability': 'Check local guidelines',
                    'energy_saved': 'Varies'
                },
                'conservation_metrics': {
                    'energy_per_kg': 'Unknown',
                    'water_per_kg': 'Unknown',
                    'co2_per_kg': 'Unknown',
                    'avg_weight': {
                        'default': 0.1
                    }
                }
            }
        
        return waste_info[class_name]
