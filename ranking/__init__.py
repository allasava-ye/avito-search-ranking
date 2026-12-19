from prepare import cache


folder = cache / 'ranking'
test_days = range(8, 13)
days = (*range(5), *test_days)
check_days = (2, 3, 4)
models = [('bilinear', 91), ('gated', 91), ('bilinear', 25), ('bilinear', 53), ('gated', 25), ('gated', 53)]
