def teaching_predict(model, frame):
    require_schema(frame)
    prepared = frame.rename(columns={"MonthlyCharges": "monthlycharges"})
    return model.predict(prepared)
