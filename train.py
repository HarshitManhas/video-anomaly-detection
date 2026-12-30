from detector import load_ped2, train_all, Detector, calibrate, evaluate

if __name__ == '__main__':
    train,test,labels = load_ped2()
    bundle, history = train_all(train)
    detector = Detector(bundle)
    thresholds = calibrate(detector,train[14:])
    metrics,frames,regions = evaluate(detector,test,labels,thresholds)
    print(metrics.round(4).to_string(index=False))
