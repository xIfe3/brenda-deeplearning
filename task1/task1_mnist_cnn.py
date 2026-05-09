import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


# use gpu if available otherwise fall back to cpu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'running on: {device}')

# tweakable training settings
lr = 0.001
bs = 64
epochs = 10

# normalisation values taken from the mnist dataset mean and std
transform = transforms.Compose([
  transforms.ToTensor(),
  transforms.Normalize((0.1307,), (0.3081,))
])

train_data = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_data = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=bs, shuffle=True)
test_loader = DataLoader(test_data, batch_size=bs, shuffle=False)

print(f'train: {len(train_data)} samples, test: {len(test_data)} samples')

def show_samples(loader):
    imgs, labels = next(iter(loader))

    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    fig.suptitle('Sample MNIST Images')

    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i].squeeze(), cmap='gray')
        ax.set_title(f'label: {labels[i].item()}')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('sample_images.png', dpi=150)
    plt.show()


class BaselineCNN(nn.Module):
    def __init__(self):
        super(BaselineCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # 28x28 -> 14x14
        x = self.pool(self.relu(self.conv2(x)))  # 14x14 -> 7x7
        x = x.view(-1, 32 * 7 * 7)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class DeeperCNN(nn.Module):
    def __init__(self):
        super(DeeperCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        # after 2 pool layers image is 7x7, third conv doesnt pool
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))  # 28 -> 14
        x = self.pool(self.relu(self.conv2(x)))  # 14 -> 7
        x = self.relu(self.conv3(x))             # stays 7x7
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class BNormCNN(nn.Module):
    def __init__(self):
        super(BNormCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.relu(self.bn3(self.conv3(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def train_model(model, train_loader, test_loader, epochs=10, lr=0.001):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {
        'train_loss': [], 'test_loss': [],
        'train_acc': [], 'test_acc': []
    }

    for epoch in range(epochs):

        # ---- training ----
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total

        # ---- evaluation ----
        model.eval()
        test_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)

                test_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        test_loss = test_loss / len(test_loader)
        test_acc = 100 * correct / total

        history['train_loss'].append(train_loss)
        history['test_loss'].append(test_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)

        print(f'epoch {epoch+1}/{epochs} | '
              f'train loss: {train_loss:.4f} | train acc: {train_acc:.2f}% | '
              f'test loss: {test_loss:.4f} | test acc: {test_acc:.2f}%')

    return history


def evaluate_model(model, test_loader, model_name='model'):
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # print classification report
    print(f'\n--- {model_name} evaluation ---')
    print(classification_report(all_labels, all_preds, target_names=[str(i) for i in range(10)]))

    # confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('actual')
    plt.xlabel('predicted')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{model_name}.png', dpi=150)
    plt.show()


def plot_results(all_results):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, history in all_results.items():
        axes[0].plot(history['train_loss'], label=f'{name} train')
        axes[0].plot(history['test_loss'], linestyle='--', label=f'{name} test')

        axes[1].plot(history['train_acc'], label=f'{name} train')
        axes[1].plot(history['test_acc'], linestyle='--', label=f'{name} test')

    axes[0].set_title('Loss Curves')
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('loss')
    axes[0].legend()

    axes[1].set_title('Accuracy Curves')
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('accuracy (%)')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150)
    plt.show()


if __name__ == '__main__':

    # quick look at the data
    show_samples(train_loader)

    # define all models
    models = {
        'BaselineCNN': BaselineCNN().to(device),
        'DeeperCNN': DeeperCNN().to(device),
        'BNormCNN': BNormCNN().to(device)
    }

    all_results = {}

    for name, model in models.items():
        print(f'\n========== training {name} ==========')
        history = train_model(model, train_loader, test_loader, epochs=epochs, lr=lr)
        all_results[name] = {'history': history, 'model': model}

    # plot the comparison
    plot_results({name: v['history'] for name, v in all_results.items()})

    # find best model by test accuracy
    best_name = max(all_results, key=lambda n: all_results[n]['history']['test_acc'][-1])
    print(f'\nbest model: {best_name}')

    # detailed evaluation on best model only
    evaluate_model(all_results[best_name]['model'], test_loader, model_name=best_name)
