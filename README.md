# CSCI 441/541 Research Assignment: Pneumonia CNN (Chidubem Okoye)

Setup:  pip install torch torchvision medmnist scikit-learn matplotlib
Data:   python3 -c "from medmnist import PneumoniaMNIST; [PneumoniaMNIST(split=s, download=True, root='data', size=128) for s in ['train','val','test']]"
Train:  python3 train.py --epochs 20      # ~13 min on a 2-core CPU, writes best_model.pt, history.json
Test:   python3 evaluate.py               # test metrics + figs/

Included: train_log.txt (training run output), test_log.txt (test-set evaluation output),
best_model.pt (trained weights, epoch 18), figs/ (all report figures).
Result on 624 unseen test images: 96.6% accuracy, ROC-AUC 0.991, sensitivity 97.4%, specificity 95.3%.
