#!/usr/bin/env python3
"""Label encoding & one-hot encoding for ML — zero deps."""

class LabelEncoder:
    def __init__(self): self.classes = {}; self.inverse = {}
    def fit(self, labels):
        unique = sorted(set(labels))
        self.classes = {l:i for i,l in enumerate(unique)}
        self.inverse = {i:l for l,i in self.classes.items()}
        return self
    def transform(self, labels): return [self.classes[l] for l in labels]
    def inverse_transform(self, codes): return [self.inverse[c] for c in codes]
    def fit_transform(self, labels): return self.fit(labels).transform(labels)

class OneHotEncoder:
    def __init__(self): self.le = LabelEncoder()
    def fit(self, labels): self.le.fit(labels); self.n = len(self.le.classes); return self
    def transform(self, labels):
        codes = self.le.transform(labels)
        return [[1 if j==c else 0 for j in range(self.n)] for c in codes]
    def fit_transform(self, labels): return self.fit(labels).transform(labels)

def test():
    le = LabelEncoder()
    data = ["cat", "dog", "cat", "bird", "dog"]
    codes = le.fit_transform(data)
    assert codes == [1, 2, 1, 0, 2]  # bird=0, cat=1, dog=2
    assert le.inverse_transform(codes) == data
    ohe = OneHotEncoder()
    hot = ohe.fit_transform(data)
    assert hot[0] == [0,1,0]  # cat
    assert hot[3] == [1,0,0]  # bird
    print(f"Labels: {codes}")
    print(f"One-hot: {hot}")
    print("All tests passed!")

if __name__ == "__main__": test()
