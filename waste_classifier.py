import torch
import torchvision.transforms as transforms
from torchvision import models
from torch import nn
from PIL import Image
import json
import os

class WasteClassifier:
    def __init__(self, model_path='waste_cnn_best.pt'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model architecture
        self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        # Replace classifier head
        self.model.classifier[1] = nn.Linear(self.model.last_channel, 5)  # 5 waste categories
        
        # Load state dict
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])
        
        # Waste categories and their recycling information
        self.waste_info = {
            'plastic': {
                'recycling_steps': [
                    'Clean and dry the plastic item',
                    'Check the recycling number (1-7)',
                    'Remove any non-plastic components',
                    'Place in appropriate recycling bin',
                    'Consider upcycling for creative reuse'
                ],
                'environmental_impact': {
                    'energy_saved': '5.5 kWh per kg',
                    'co2_reduced': '2.5 kg per kg',
                    'water_saved': '30 liters per kg'
                }
            },
            'paper': {
                'recycling_steps': [
                    'Remove any non-paper components',
                    'Flatten cardboard boxes',
                    'Keep paper clean and dry',
                    'Place in paper recycling bin',
                    'Consider composting if soiled'
                ],
                'environmental_impact': {
                    'energy_saved': '4.0 kWh per kg',
                    'co2_reduced': '1.5 kg per kg',
                    'water_saved': '26 liters per kg'
                }
            },
            'metal': {
                'recycling_steps': [
                    'Clean and dry metal items',
                    'Separate different metal types',
                    'Remove any non-metal components',
                    'Place in metal recycling bin',
                    'Consider scrap metal collection'
                ],
                'environmental_impact': {
                    'energy_saved': '14.0 kWh per kg',
                    'co2_reduced': '4.5 kg per kg',
                    'water_saved': '40 liters per kg'
                }
            },
            'glass': {
                'recycling_steps': [
                    'Rinse glass containers',
                    'Remove lids and caps',
                    'Separate by color if required',
                    'Place in glass recycling bin',
                    'Handle broken glass carefully'
                ],
                'environmental_impact': {
                    'energy_saved': '4.2 kWh per kg',
                    'co2_reduced': '1.2 kg per kg',
                    'water_saved': '20 liters per kg'
                }
            },
            'organic': {
                'recycling_steps': [
                    'Separate food waste from packaging',
                    'Compost at home if possible',
                    'Use municipal composting if available',
                    'Consider vermicomposting',
                    'Use compost for gardening'
                ],
                'environmental_impact': {
                    'energy_saved': '0.5 kWh per kg',
                    'co2_reduced': '0.8 kg per kg',
                    'water_saved': '15 liters per kg'
                }
            }
        }

    def classify_waste(self, image_path):
        """Classify waste from an image and return detailed information."""
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            # Get prediction
            with torch.no_grad():
                outputs = self.model(image_tensor)
                _, predicted = torch.max(outputs, 1)
                confidence = torch.nn.functional.softmax(outputs, dim=1)[0][predicted].item()
                
            # Get waste category
            waste_categories = list(self.waste_info.keys())
            waste_type = waste_categories[predicted.item()]
            
            return {
                'waste_type': waste_type,
                'confidence': confidence,
                'recycling_steps': self.waste_info[waste_type]['recycling_steps'],
                'environmental_impact': self.waste_info[waste_type]['environmental_impact']
            }
            
        except Exception as e:
            return {'error': str(e)}

    def print_recycling_guide(self, classification_result):
        """Print a formatted recycling guide based on classification results."""
        if 'error' in classification_result:
            print(f"Error: {classification_result['error']}")
            return
            
        print("\n=== Waste Classification Results ===")
        print(f"Waste Type: {classification_result['waste_type'].title()}")
        print(f"Confidence: {classification_result['confidence']:.2%}")
        
        print("\n=== Recycling Steps ===")
        for i, step in enumerate(classification_result['recycling_steps'], 1):
            print(f"{i}. {step}")
            
        print("\n=== Environmental Impact ===")
        impact = classification_result['environmental_impact']
        print(f"Energy Saved: {impact['energy_saved']}")
        print(f"CO2 Reduced: {impact['co2_reduced']}")
        print(f"Water Saved: {impact['water_saved']}")

def main():
    # Initialize classifier
    classifier = WasteClassifier()
    
    # Example usage
    image_path = input("Enter the path to your waste image: ")
    if os.path.exists(image_path):
        result = classifier.classify_waste(image_path)
        classifier.print_recycling_guide(result)
    else:
        print("Error: Image file not found.")

if __name__ == "__main__":
    main() 