// Сохранённые учебные примеры; это не реальные прогнозы моделей.
function comparePredictions(input) {
  if (input === '') return 'Enter a demo code.';
  const code = input.trim();
  if (code === 'DEMO-01') return 'SVM: Stay | KNN: Leave';
  return 'Demo code not found.';
}
if (typeof module !== 'undefined') module.exports = { comparePredictions };
