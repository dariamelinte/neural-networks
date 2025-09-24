import re
import matplotlib.pyplot as plt
import numpy as np
import glob
import os
from datetime import datetime

class TrainingLogAnalyzer:
    def __init__(self):
        self.epochs = []
        self.losses = []
        self.accuracies = []
        self.log_file = None
    
    def find_latest_log_file(self, pattern="training_log_*.txt"):
        log_files = glob.glob(pattern)
        if not log_files:
            print(f"No log files found matching pattern: {pattern}")
            return None

        latest_file = max(log_files, key=os.path.getmtime)
        print(f"Using log file: {latest_file}")
        return latest_file
    
    def parse_log_file(self, log_file_path=None):
        if log_file_path is None:
            log_file_path = self.find_latest_log_file()
        
        if log_file_path is None:
            return False
        
        self.log_file = log_file_path

        epoch_pattern = r'Epoch (\d+)/\d+ completed:'
        loss_pattern = r'Training Loss: ([\d\.]+)'
        accuracy_pattern = r'Training Accuracy: ([\d\.]+)'
        
        try:
            with open(log_file_path, 'r', encoding='utf-8') as file:
                content = file.read()

            epoch_matches = re.findall(epoch_pattern, content)
            loss_matches = re.findall(loss_pattern, content)
            accuracy_matches = re.findall(accuracy_pattern, content)

            self.epochs = [int(epoch) for epoch in epoch_matches]
            self.losses = [float(loss) for loss in loss_matches]
            self.accuracies = [float(acc) for acc in accuracy_matches]
            
            print(f"Parsed {len(self.epochs)} epochs from log file")
            print(f"Loss range: {min(self.losses):.4f} - {max(self.losses):.4f}")
            print(f"Accuracy range: {min(self.accuracies):.4f} - {max(self.accuracies):.4f}")
            
            return True
            
        except Exception as e:
            print(f"Error parsing log file: {e}")
            return False
    
    def create_training_plots(self):
        if not self.epochs:
            print("No data to plot. Please parse a log file first.")
            return
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Training Analysis - {os.path.basename(self.log_file)}', fontsize=16)
        
        # 1. Loss over epochs
        ax1.plot(self.epochs, self.losses, 'b-', linewidth=2, marker='o', markersize=3)
        ax1.set_title('Training Loss Over Epochs')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, max(self.epochs) + 1)
        
        # 2. Accuracy over epochs
        ax2.plot(self.epochs, self.accuracies, 'g-', linewidth=2, marker='o', markersize=3)
        ax2.set_title('Training Accuracy Over Epochs')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, max(self.epochs) + 1)
        ax2.set_ylim(0, 1)
        
        # 3. Loss distribution (histogram)
        ax3.hist(self.losses, bins=30, alpha=0.7, color='blue', edgecolor='black')
        ax3.set_title('Loss Distribution')
        ax3.set_xlabel('Loss Value')
        ax3.set_ylabel('Frequency')
        ax3.grid(True, alpha=0.3)
        
        # 4. Accuracy distribution (histogram)
        ax4.hist(self.accuracies, bins=30, alpha=0.7, color='green', edgecolor='black')
        ax4.set_title('Accuracy Distribution')
        ax4.set_xlabel('Accuracy Value')
        ax4.set_ylabel('Frequency')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plot_filename = f"training_analysis_{timestamp}.png"
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved as: {plot_filename}")
        
        plt.show()
    
    def create_scatter_plot(self):
        if not self.epochs:
            print("No data to plot. Please parse a log file first.")
            return
        
        plt.figure(figsize=(10, 8))
        
        scatter = plt.scatter(self.losses, self.accuracies, c=self.epochs, 
                            cmap='viridis', alpha=0.7, s=50)
        
        plt.colorbar(scatter, label='Epoch')
        plt.xlabel('Training Loss')
        plt.ylabel('Training Accuracy')
        plt.title('Loss vs Accuracy Relationship (Color = Epoch)')
        plt.grid(True, alpha=0.3)
        
        # Add trend line
        z = np.polyfit(self.losses, self.accuracies, 1)
        p = np.poly1d(z)
        plt.plot(self.losses, p(self.losses), "r--", alpha=0.8, linewidth=2, 
                label=f'Trend line (slope: {z[0]:.2f})')
        plt.legend()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        scatter_filename = f"loss_vs_accuracy_{timestamp}.png"
        plt.savefig(scatter_filename, dpi=300, bbox_inches='tight')
        print(f"Scatter plot saved as: {scatter_filename}")
        
        plt.show()
    
    def print_statistics(self):
        if not self.epochs:
            print("No data available. Please parse a log file first.")
            return
        
        print("\n" + "="*50)
        print("TRAINING STATISTICS")
        print("="*50)
        
        print(f"Total Epochs: {len(self.epochs)}")
        print(f"Epoch Range: {min(self.epochs)} - {max(self.epochs)}")
        
        print(f"\nLoss Statistics:")
        print(f"  Initial Loss: {self.losses[0]:.4f}")
        print(f"  Final Loss: {self.losses[-1]:.4f}")
        print(f"  Min Loss: {min(self.losses):.4f}")
        print(f"  Max Loss: {max(self.losses):.4f}")
        print(f"  Loss Improvement: {self.losses[0] - self.losses[-1]:.4f}")
        
        print(f"\nAccuracy Statistics:")
        print(f"  Initial Accuracy: {self.accuracies[0]:.4f}")
        print(f"  Final Accuracy: {self.accuracies[-1]:.4f}")
        print(f"  Min Accuracy: {min(self.accuracies):.4f}")
        print(f"  Max Accuracy: {max(self.accuracies):.4f}")
        print(f"  Accuracy Improvement: {self.accuracies[-1] - self.accuracies[0]:.4f}")
        
        if len(self.epochs) > 1:
            loss_rate = (self.losses[-1] - self.losses[0]) / len(self.epochs)
            acc_rate = (self.accuracies[-1] - self.accuracies[0]) / len(self.epochs)
            print(f"\nImprovement per Epoch:")
            print(f"  Loss change per epoch: {loss_rate:.6f}")
            print(f"  Accuracy change per epoch: {acc_rate:.6f}")

def main():
    analyzer = TrainingLogAnalyzer()

    for _, _, files in os.walk('.'):
        for file in files:
            if not file.startswith('training_log_') or not file.endswith('.txt'):
                continue

            print(file)
    
            if analyzer.parse_log_file(file):
                print("\nGenerating analysis...")
                analyzer.print_statistics()
                analyzer.create_training_plots()
                analyzer.create_scatter_plot()
            else:
                print("Failed to parse log file.")

if __name__ == "__main__":
    main()