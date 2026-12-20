(function () {
  const compare = typeof module !== 'undefined' && module.exports
    ? require('./compare.js').comparePredictions : comparePredictions;
  const cases = [
    ['Обычная проверка: известный код', 'DEMO-01', 'SVM: Stay | KNN: Leave'],
    ['Предположительная проверка: три пробела', '   ', 'Enter a demo code.'],
    ['Обычная проверка: пустая строка', '', 'Enter a demo code.'],
    ['Обычная проверка: неизвестный код', 'UNKNOWN', 'Demo code not found.']
  ];
  let failures = 0;
  const lines = cases.map(function (test) {
    const actual = compare(test[1]);
    const passed = actual === test[2];
    if (!passed) failures += 1;
    return (passed ? 'PASS' : 'FAIL') + ' — ' + test[0] + '\n  expected: ' + test[2] + '\n  actual:   ' + actual;
  });
  const output = lines.join('\n') + '\nИтого: ' + (cases.length - failures) + '/' + cases.length;
  if (typeof document !== 'undefined') document.getElementById('results').textContent = output;
  if (typeof module !== 'undefined' && module.exports) { console.log(output); process.exitCode = failures ? 1 : 0; }
}());
