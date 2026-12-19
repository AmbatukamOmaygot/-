from pathlib import Path
import math
import random

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import Ridge


# Параметры
S = 100

DT = 0.005
SAMPLE_DT = 0.02
WARMUP_TIME = 20.0
N_SAMPLES = 12_000

TRAIN_START, TRAIN_END = 0, 7_200
VAL_START, VAL_END = 7_200, 9_600
TEST_START, TEST_END = 9_600, 12_000

L_MAIN = 64
L_CONTROL = 1
HORIZON = 200
START_STRIDE = 50
SEEDS = (11, 23, 37)
EPOCHS = 50
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0)


HIDDEN_CONFIGS = {
    "64": (64,),
    "128-128": (128, 128),
}

OUTPUT_DIR = Path("lorenz_results")
OUTPUT_DIR.mkdir(exist_ok=True)
SHOW_PLOTS = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Система Лоренца и RK4
def lorenz_rhs(state: np.ndarray, rho: float) -> np.ndarray:

    x, y, z = state
    return np.array(
        [
            10.0 * (y - x),
            x * (rho - z) - y,
            x * y - (8.0 / 3.0) * z,
        ],
        dtype=float,
    )


def rk4_step(state: np.ndarray, dt: float, rho: float) -> np.ndarray:

    k1 = lorenz_rhs(state, rho)
    k2 = lorenz_rhs(state + 0.5 * dt * k1, rho)
    k3 = lorenz_rhs(state + 0.5 * dt * k2, rho)
    k4 = lorenz_rhs(state + dt * k3, rho)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate_state(
    initial_state: np.ndarray, rho: float, dt: float, total_time: float
) -> np.ndarray:

    n_steps_float = total_time / dt
    n_steps = int(round(n_steps_float))
    if not math.isclose(n_steps * dt, total_time, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError("total_time должно быть кратно шагу dt.")

    state = np.asarray(initial_state, dtype=float).copy()
    for _ in range(n_steps):
        state = rk4_step(state, dt, rho)
    return state


def integrate_path(
    initial_state: np.ndarray, rho: float, dt: float, total_time: float
) -> np.ndarray:

    n_steps_float = total_time / dt
    n_steps = int(round(n_steps_float))
    if not math.isclose(n_steps * dt, total_time, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError("total_time должно быть кратно шагу dt.")

    path = np.empty((n_steps + 1, 3), dtype=float)
    path[0] = np.asarray(initial_state, dtype=float)
    for i in range(n_steps):
        path[i + 1] = rk4_step(path[i], dt, rho)
    return path


def sample_x_series(
    state_after_warmup: np.ndarray,
    rho: float,
    n_samples: int,
    dt: float = DT,
    sample_dt: float = SAMPLE_DT,
) -> np.ndarray:

    steps_per_sample_float = sample_dt / dt
    steps_per_sample = int(round(steps_per_sample_float))
    if not math.isclose(
        steps_per_sample * dt, sample_dt, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError("SAMPLE_DT должно быть кратно DT.")

    state = np.asarray(state_after_warmup, dtype=float).copy()
    observations = np.empty(n_samples, dtype=float)

    for i in range(n_samples):

        observations[i] = state[0]
        for _ in range(steps_per_sample):
            state = rk4_step(state, dt, rho)

    return observations


def generate_lorenz_data(
    initial_state: np.ndarray, rho: float, n_samples: int
) -> tuple[np.ndarray, np.ndarray]:

    warmed_state = integrate_state(initial_state, rho, DT, WARMUP_TIME)
    observations = sample_x_series(warmed_state, rho, n_samples)
    return observations, warmed_state


print("=" * 78)
print("ШАГ 1. ГЕНЕРАЦИЯ ДАННЫХ И ПРОВЕРКА RK4")
print("=" * 78)

if not (1 <= S <= 9999):
    raise ValueError("S должно быть целым числом от 1 до 9999.")

rho = 27.0 + 0.05 * (S % 40)
x0 = 1.0 + 0.01 * (S % 100)
initial_state = np.array([x0, 1.0, 1.0], dtype=float)

print(f"s = {S}")
print(f"rho = {rho:.6f}")
print(f"Начальное состояние = {initial_state}")
print(f"Устройство PyTorch: {DEVICE}")


warmed_state = integrate_state(initial_state, rho, DT, WARMUP_TIME)

path_coarse = integrate_path(warmed_state, rho, 0.005, 1.0)
path_fine = integrate_path(warmed_state, rho, 0.0025, 1.0)

max_rk4_difference = np.max(np.abs(path_coarse[:, 0] - path_fine[::2, 0]))
print(
    "Максимальная разность x на общих узлах за интервал длины 1: "
    f"{max_rk4_difference:.10e}"
)

q_data = sample_x_series(warmed_state, rho, N_SAMPLES)
print(f"Сгенерировано наблюдений: {len(q_data)}")


print("\n" + "=" * 78)
print("ШАГ 2. РАЗБИЕНИЕ ДАННЫХ И НОРМИРОВКА")
print("=" * 78)

# Подготовка данных
train_q = q_data[TRAIN_START:TRAIN_END]
val_q = q_data[VAL_START:VAL_END]
test_q = q_data[TEST_START:TEST_END]


mu = float(np.mean(train_q))
sigma = float(np.std(train_q))
if sigma <= 0.0:
    raise ValueError("Стандартное отклонение train равно нулю.")


all_r = (q_data - mu) / sigma
train_r = all_r[TRAIN_START:TRAIN_END]
val_r = all_r[VAL_START:VAL_END]
test_r = all_r[TEST_START:TEST_END]

print(f"train: {len(train_r)} отсчётов, индексы 0...7199")
print(f"val:   {len(val_r)} отсчётов, индексы 7200...9599")
print(f"test:  {len(test_r)} отсчётов, индексы 9600...11999")
print(f"mu(train) = {mu:.8f}; sigma(train) = {sigma:.8f}")


def make_supervised_data(
    series: np.ndarray, target_indices: np.ndarray, input_length: int
) -> tuple[np.ndarray, np.ndarray]:

    target_indices = np.asarray(target_indices, dtype=int)
    if len(target_indices) == 0:
        raise ValueError("Список целевых индексов пуст.")
    if np.min(target_indices) < input_length or np.max(target_indices) >= len(series):
        raise ValueError("Индекс цели не позволяет построить полное входное окно.")

    X = np.stack([series[j - input_length : j] for j in target_indices])
    y = series[target_indices]
    return X.astype(np.float32), y.astype(np.float32)


def make_split_data(
    split_series: np.ndarray, input_length: int
) -> tuple[np.ndarray, np.ndarray]:

    local_targets = np.arange(input_length, len(split_series))
    return make_supervised_data(split_series, local_targets, input_length)


X_train_main, y_train_main = make_split_data(train_r, L_MAIN)
X_train_ctrl, y_train_ctrl = make_split_data(train_r, L_CONTROL)


val_target_indices = np.arange(VAL_START + L_MAIN, VAL_END)
X_val_main, y_val = make_supervised_data(all_r, val_target_indices, L_MAIN)
X_val_ctrl, _ = make_supervised_data(all_r, val_target_indices, L_CONTROL)


test_target_indices = np.arange(TEST_START + L_MAIN, TEST_END)
X_test_main, y_test = make_supervised_data(all_r, test_target_indices, L_MAIN)
X_test_ctrl, _ = make_supervised_data(all_r, test_target_indices, L_CONTROL)

print(f"Обучающих окон основной сети: {len(X_train_main)}")
print(f"Обучающих окон контрольной сети: {len(X_train_ctrl)}")
print(f"Общих одношаговых целей val: {len(y_val)}")
print(f"Общих одношаговых целей test: {len(y_test)}")


print("\n" + "=" * 78)
print("ШАГ 3. ОБУЧЕНИЕ НЕЙРОСЕТЕЙ И ВЫБОР КОНФИГУРАЦИИ")
print("=" * 78)


# Нейросети
class MLP(nn.Module):


    def __init__(self, input_size: int, hidden_sizes: tuple[int, ...]):
        super().__init__()
        layers: list[nn.Module] = []
        previous_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(previous_size, hidden_size))
            layers.append(nn.ReLU())
            previous_size = hidden_size

        layers.append(nn.Linear(previous_size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def train_mlp(
    input_size: int,
    hidden_sizes: tuple[int, ...],
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
) -> MLP:

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = MLP(input_size, hidden_sizes).to(DEVICE)
    if count_parameters(model) > 100_000:
        raise ValueError("Число параметров сети превышает ограничение 100 000.")

    X_tensor = torch.from_numpy(np.asarray(X_train, dtype=np.float32)).to(DEVICE)
    y_tensor = torch.from_numpy(np.asarray(y_train, dtype=np.float32)).view(-1, 1).to(DEVICE)


    shuffle_generator = torch.Generator(device="cpu")
    shuffle_generator.manual_seed(seed)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss_sum = 0.0
        n_seen = 0
        permutation = torch.randperm(len(X_tensor), generator=shuffle_generator)

        for batch_start in range(0, len(X_tensor), BATCH_SIZE):
            batch_indices = permutation[batch_start : batch_start + BATCH_SIZE].to(DEVICE)
            batch_X = X_tensor[batch_indices]
            batch_y = y_tensor[batch_indices]

            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)
            loss.backward()
            optimizer.step()

            current_batch_size = len(batch_X)
            epoch_loss_sum += float(loss.item()) * current_batch_size
            n_seen += current_batch_size


        if epoch in (0, 9, 24, 49):
            mean_epoch_loss = epoch_loss_sum / max(n_seen, 1)
            print(
                f"    epoch {epoch + 1:02d}/{EPOCHS}: "
                f"train MSE = {mean_epoch_loss:.6f}"
            )

    return model


def predict_mlp_numpy(model: MLP, X: np.ndarray) -> np.ndarray:


    cached_layers = getattr(model, "_numpy_inference_layers", None)
    if cached_layers is None:
        cached_layers = []
        for layer in model.net:
            if isinstance(layer, nn.Linear):
                weight = layer.weight.detach().cpu().numpy().T.copy()
                bias = layer.bias.detach().cpu().numpy().copy()
                cached_layers.append(("linear", weight, bias))
            elif isinstance(layer, nn.ReLU):
                cached_layers.append(("relu", None, None))
            else:
                raise TypeError(f"Неподдерживаемый слой MLP: {type(layer).__name__}")
        model._numpy_inference_layers = cached_layers

    values = np.asarray(X, dtype=np.float32).copy()
    for layer_type, weight, bias in cached_layers:
        if layer_type == "linear":
            values = values @ weight + bias
        else:
            values = np.maximum(values, 0.0)
    return values.reshape(-1)


def predict_mlp(model: MLP, X: np.ndarray) -> np.ndarray:

    return predict_mlp_numpy(model, X)


val_starts = np.arange(7263, 9363 + 1, START_STRIDE, dtype=int)
test_starts = np.arange(9663, 11763 + 1, START_STRIDE, dtype=int)
if len(val_starts) != 43 or len(test_starts) != 43:
    raise RuntimeError("Проверка числа свободных стартов: должно быть 43 в каждой части.")


def free_running_forecast(
    model_kind: str,
    model,
    initial_histories: np.ndarray,
    steps: int = HORIZON,
    input_length: int = L_MAIN,
) -> np.ndarray:


    histories = np.asarray(initial_histories, dtype=float).copy()
    if histories.ndim != 2 or histories.shape[1] != L_MAIN:
        raise ValueError("Начальные истории должны иметь форму (N, 64).")

    if model_kind == "mlp":
        windows = histories[:, -input_length:].copy()
    elif model_kind in ("ridge", "constant"):
        windows = histories.copy()
        if windows.shape[1] != L_MAIN:
            raise ValueError("Для Ridge и constant требуется история длины 64.")
    else:
        raise ValueError(f"Неизвестный тип модели: {model_kind}")

    predictions = np.empty((len(windows), steps), dtype=float)

    for h in range(steps):
        if model_kind == "mlp":
            next_values = predict_mlp_numpy(model, windows)
        elif model_kind == "ridge":
            next_values = model.predict(windows)
        else:
            next_values = windows[:, -1]

        predictions[:, h] = next_values

        windows = np.concatenate([windows[:, 1:], next_values[:, None]], axis=1)

    return predictions


def get_initial_histories(
    series: np.ndarray, start_indices: np.ndarray
) -> np.ndarray:

    histories = []
    for t in start_indices:
        start = int(t) - L_MAIN + 1
        end = int(t) + 1
        if start < 0 or end > len(series):
            raise ValueError(f"Невозможно построить 64-точечную историю для t={t}.")
        histories.append(series[start:end])
    return np.stack(histories)


def evaluate_free_running(
    model_kind: str,
    model,
    series: np.ndarray,
    start_indices: np.ndarray,
    input_length: int = L_MAIN,
    steps: int = HORIZON,
    noise_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:


    initial_histories = get_initial_histories(series, start_indices)
    if noise_matrix is not None:
        if noise_matrix.shape != initial_histories.shape:
            raise ValueError("Матрица шума должна иметь ту же форму, что и истории (N,64).")
        initial_histories = initial_histories + noise_matrix

    predictions = free_running_forecast(
        model_kind, model, initial_histories, steps=steps, input_length=input_length
    )

    true_future = np.stack(
        [series[int(t) + 1 : int(t) + 1 + steps] for t in start_indices]
    )
    if true_future.shape != predictions.shape:
        raise RuntimeError("Размеры прогноза и истинного будущего не совпали.")

    errors = predictions - true_future
    nrmse_curve = np.sqrt(np.mean(errors**2, axis=0))
    return nrmse_curve, predictions, true_future


def print_horizon_metrics(title: str, curve: np.ndarray) -> None:
    print(
        f"{title}: "
        f"h=1: {curve[0]:.5f}; "
        f"h=10: {curve[9]:.5f}; "
        f"h=50: {curve[49]:.5f}; "
        f"h=200: {curve[199]:.5f}"
    )


def print_seed_summary(title: str, curves_matrix: np.ndarray) -> None:

    mean_curve = np.mean(curves_matrix, axis=0)
    std_curve = np.std(curves_matrix, axis=0, ddof=1)
    parts = []
    for h in (1, 10, 50, 200):
        parts.append(f"h={h}: {mean_curve[h - 1]:.5f} +/- {std_curve[h - 1]:.5f}")
    print(f"{title} (mean +/- std по seed): " + "; ".join(parts))


CONFIG_SELECTION_SEED = 11
all_search_results: dict[str, dict] = {}
network_training_sets = {
    "Main L=64": (L_MAIN, X_train_main, y_train_main),
    "Control L=1": (L_CONTROL, X_train_ctrl, y_train_ctrl),
}


for network_name, (input_length, X_train, y_train) in network_training_sets.items():
    print(f"\n--- Подбор конфигурации: {network_name} ---")
    network_results = {}

    for config_name, hidden_sizes in HIDDEN_CONFIGS.items():
        temporary_model = MLP(input_length, hidden_sizes)
        n_parameters = count_parameters(temporary_model)
        if n_parameters > 100_000:
            raise ValueError(f"Конфигурация {config_name} превышает лимит параметров.")

        print(
            f"Конфигурация {config_name}, скрытые слои={hidden_sizes}, "
            f"параметров={n_parameters}"
        )
        print(f"  Пробное обучение для выбора конфигурации: seed={CONFIG_SELECTION_SEED}")
        candidate_model = train_mlp(
            input_length, hidden_sizes, X_train, y_train, CONFIG_SELECTION_SEED
        )
        val_curve, _, _ = evaluate_free_running(
            "mlp",
            candidate_model,
            all_r,
            val_starts,
            input_length=input_length,
            steps=HORIZON,
        )
        val_nrmse50 = float(val_curve[49])
        print(f"  val NRMSE(50) = {val_nrmse50:.6f}")

        network_results[config_name] = {
            "hidden_sizes": hidden_sizes,
            "parameters": n_parameters,
            "selection_model": candidate_model,
            "val_nrmse50": val_nrmse50,
        }

    chosen_config = min(
        network_results,
        key=lambda name: network_results[name]["val_nrmse50"],
    )
    chosen_result = network_results[chosen_config]
    print(f"Выбрана конфигурация {network_name}: {chosen_config}")
    print(
        f"  Параметров: {chosen_result['parameters']}; "
        f"val NRMSE(50), seed={CONFIG_SELECTION_SEED}: "
        f"{chosen_result['val_nrmse50']:.6f}"
    )

    all_search_results[network_name] = {
        "configurations": network_results,
        "chosen_config": chosen_config,
        "models": {CONFIG_SELECTION_SEED: chosen_result["selection_model"]},
        "input_length": input_length,
        "hidden_sizes": chosen_result["hidden_sizes"],
        "X_train": X_train,
        "y_train": y_train,
    }


for network_name, result in all_search_results.items():
    for seed in SEEDS:
        if seed == CONFIG_SELECTION_SEED:
            continue
        print(f"\nФинальное обучение {network_name}, seed={seed}")
        result["models"][seed] = train_mlp(
            result["input_length"],
            result["hidden_sizes"],
            result["X_train"],
            result["y_train"],
            seed,
        )

    selected_val_scores = []
    for seed in SEEDS:
        val_curve, _, _ = evaluate_free_running(
            "mlp",
            result["models"][seed],
            all_r,
            val_starts,
            input_length=result["input_length"],
            steps=HORIZON,
        )
        selected_val_scores.append(float(val_curve[49]))

    result["selected_val_scores"] = np.asarray(selected_val_scores, dtype=float)
    print(
        f"{network_name}: выбранная конфигурация {result['chosen_config']}; "
        "val NRMSE(50) по seed = "
        f"{np.mean(selected_val_scores):.6f} +/- "
        f"{np.std(selected_val_scores, ddof=1):.6f}"
    )

main_config = all_search_results["Main L=64"]["chosen_config"]
control_config = all_search_results["Control L=1"]["chosen_config"]
main_models = all_search_results["Main L=64"]["models"]
control_models = all_search_results["Control L=1"]["models"]


print("\n" + "=" * 78)
print("ШАГ 4. RIDGE AR(64), ПОСТОЯННЫЙ ПРОГНОЗ И ОДНОШАГОВАЯ ОЦЕНКА")
print("=" * 78)


# Базовые методы
ridge_candidates = []
for alpha in RIDGE_ALPHAS:
    candidate = Ridge(alpha=alpha, solver="svd")
    candidate.fit(X_train_main, y_train_main)
    val_predictions = candidate.predict(X_val_main)
    val_rmse = float(np.sqrt(np.mean((val_predictions - y_val) ** 2)))
    ridge_candidates.append((val_rmse, alpha))
    print(f"Ridge alpha={alpha:g}: val one-step RMSE={val_rmse:.6f}")

best_ridge_val_rmse, best_alpha = min(ridge_candidates, key=lambda item: item[0])
ridge_model = Ridge(alpha=best_alpha, solver="svd")
ridge_model.fit(X_train_main, y_train_main)
print(f"Выбран Ridge alpha={best_alpha:g} (val RMSE={best_ridge_val_rmse:.6f})")


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


constant_test_predictions = X_test_main[:, -1]
ridge_test_predictions = ridge_model.predict(X_test_main)

print("\nОдношаговый прогноз на test; у всех методов одни и те же 2336 целей:")
print(f"  Persistence (последнее значение): RMSE = {rmse(y_test, constant_test_predictions):.6f}")
print(f"  Ridge AR(64):                    RMSE = {rmse(y_test, ridge_test_predictions):.6f}")

main_one_step_by_seed = {}
for seed in SEEDS:
    pred = predict_mlp(main_models[seed], X_test_main)
    value = rmse(y_test, pred)
    main_one_step_by_seed[seed] = value
    print(f"  Main MLP ({main_config}), seed={seed}: RMSE = {value:.6f}")
main_one_step_values = np.array(list(main_one_step_by_seed.values()))
print(
    "  Main MLP, среднее +/- std по seed: "
    f"{np.mean(main_one_step_values):.6f} +/- {np.std(main_one_step_values, ddof=1):.6f}"
)

control_one_step_by_seed = {}
for seed in SEEDS:
    pred = predict_mlp(control_models[seed], X_test_ctrl)
    value = rmse(y_test, pred)
    control_one_step_by_seed[seed] = value
    print(f"  Control MLP ({control_config}), seed={seed}: RMSE = {value:.6f}")
control_one_step_values = np.array(list(control_one_step_by_seed.values()))
print(
    "  Control MLP, среднее +/- std по seed: "
    f"{np.mean(control_one_step_values):.6f} +/- {np.std(control_one_step_values, ddof=1):.6f}"
)


print("\n" + "=" * 78)
print("ШАГ 5. СВОБОДНЫЙ ПРОГНОЗ НА TEST")
print("=" * 78)


# Свободный прогноз
main_test_curves = {}
for seed in SEEDS:
    curve, _, _ = evaluate_free_running(
        "mlp", main_models[seed], all_r, test_starts, input_length=L_MAIN
    )
    main_test_curves[seed] = curve
    print_horizon_metrics(f"Main MLP seed={seed}", curve)

main_curves_matrix = np.stack([main_test_curves[seed] for seed in SEEDS])
main_curve_mean = np.mean(main_curves_matrix, axis=0)
main_curve_std = np.std(main_curves_matrix, axis=0, ddof=1)
print_horizon_metrics("Main MLP mean over seeds", main_curve_mean)
print_seed_summary("Main MLP", main_curves_matrix)

control_test_curves = {}
for seed in SEEDS:
    curve, _, _ = evaluate_free_running(
        "mlp", control_models[seed], all_r, test_starts, input_length=L_CONTROL
    )
    control_test_curves[seed] = curve
    print_horizon_metrics(f"Control MLP seed={seed}", curve)

control_curves_matrix = np.stack([control_test_curves[seed] for seed in SEEDS])
control_curve_mean = np.mean(control_curves_matrix, axis=0)
control_curve_std = np.std(control_curves_matrix, axis=0, ddof=1)
print_horizon_metrics("Control MLP mean over seeds", control_curve_mean)
print_seed_summary("Control MLP", control_curves_matrix)

ridge_test_curve, _, _ = evaluate_free_running(
    "ridge", ridge_model, all_r, test_starts
)
constant_test_curve, _, _ = evaluate_free_running(
    "constant", None, all_r, test_starts
)
print_horizon_metrics("Ridge AR(64)", ridge_test_curve)
print_horizon_metrics("Persistence", constant_test_curve)


print("\n" + "=" * 78)
print("ШАГ 6. УСТОЙЧИВОСТЬ К ШУМУ В НАЧАЛЬНОЙ ИСТОРИИ")
print("=" * 78)


# Проверка шума
noise_rng = np.random.default_rng(101)
standard_noise = noise_rng.normal(size=(len(test_starts), L_MAIN))

for noise_std in (0.01, 0.05):
    print(f"\nШумовое стандартное отклонение = {noise_std}")
    common_noise = noise_std * standard_noise


    noisy_main_curves = []
    for seed in SEEDS:
        curve, _, _ = evaluate_free_running(
            "mlp",
            main_models[seed],
            all_r,
            test_starts,
            input_length=L_MAIN,
            noise_matrix=common_noise,
        )
        noisy_main_curves.append(curve)
    noisy_main_curves = np.stack(noisy_main_curves)
    noisy_main_mean = np.mean(noisy_main_curves, axis=0)
    noisy_main_std = np.std(noisy_main_curves, axis=0, ddof=1)
    print_horizon_metrics("  Main MLP mean over seeds", noisy_main_mean)
    print(
        f"  Main MLP std по seed для NRMSE(50): {noisy_main_std[49]:.6f}"
    )


    noisy_control_curves = []
    for seed in SEEDS:
        curve, _, _ = evaluate_free_running(
            "mlp",
            control_models[seed],
            all_r,
            test_starts,
            input_length=L_CONTROL,
            noise_matrix=common_noise,
        )
        noisy_control_curves.append(curve)
    noisy_control_curves = np.stack(noisy_control_curves)
    noisy_control_mean = np.mean(noisy_control_curves, axis=0)
    print_horizon_metrics("  Control MLP mean over seeds", noisy_control_mean)


    noisy_ridge_curve, _, _ = evaluate_free_running(
        "ridge",
        ridge_model,
        all_r,
        test_starts,
        noise_matrix=common_noise,
    )
    noisy_constant_curve, _, _ = evaluate_free_running(
        "constant",
        None,
        all_r,
        test_starts,
        noise_matrix=common_noise,
    )
    print_horizon_metrics("  Ridge AR(64)", noisy_ridge_curve)
    print_horizon_metrics("  Persistence", noisy_constant_curve)


print("\n" + "=" * 78)
print("ШАГ 7. НЕЗАВИСИМАЯ ПРОВЕРКА ИЗ НАЧАЛЬНОГО СОСТОЯНИЯ (2, 1, 1)")
print("=" * 78)

# Новая траектория
new_initial_state = np.array([2.0, 1.0, 1.0], dtype=float)
new_q, new_warmed_state = generate_lorenz_data(new_initial_state, rho, L_MAIN + HORIZON)

new_r = (new_q - mu) / sigma

new_initial_history = new_r[:L_MAIN].reshape(1, L_MAIN)
new_true_future = new_r[L_MAIN : L_MAIN + HORIZON]


main_seed11 = main_models[11]
new_main_prediction = free_running_forecast(
    "mlp", main_seed11, new_initial_history, steps=HORIZON, input_length=L_MAIN
)[0]
new_ridge_prediction = free_running_forecast(
    "ridge", ridge_model, new_initial_history, steps=HORIZON
)[0]
new_constant_prediction = free_running_forecast(
    "constant", None, new_initial_history, steps=HORIZON
)[0]

print("RMSE на 200 будущих отсчётах новой траектории:")
print(f"  Main MLP seed=11: {rmse(new_true_future, new_main_prediction):.6f}")
print(f"  Ridge AR(64):     {rmse(new_true_future, new_ridge_prediction):.6f}")
print(f"  Persistence:     {rmse(new_true_future, new_constant_prediction):.6f}")

for horizon in (1, 10, 50, 200):
    print(
        f"  Main MLP seed=11, ошибка на h={horizon}: "
        f"{abs(new_main_prediction[horizon - 1] - new_true_future[horizon - 1]):.6f}"
    )


print("\n" + "=" * 78)
print("ШАГ 8. СОХРАНЕНИЕ ГРАФИКОВ")
print("=" * 78)


# Графики
h_axis = np.arange(1, HORIZON + 1)

plt.figure(figsize=(11, 6))
plt.plot(h_axis, main_curve_mean, label=f"Main MLP, config={main_config}")
plt.fill_between(
    h_axis,
    np.maximum(main_curve_mean - main_curve_std, 0.0),
    main_curve_mean + main_curve_std,
    alpha=0.2,
)
plt.plot(h_axis, control_curve_mean, label=f"Control MLP, config={control_config}")
plt.fill_between(
    h_axis,
    np.maximum(control_curve_mean - control_curve_std, 0.0),
    control_curve_mean + control_curve_std,
    alpha=0.2,
)
plt.plot(h_axis, ridge_test_curve, label="Ridge AR(64)")
plt.plot(h_axis, constant_test_curve, label="Persistence")
plt.xlabel("Горизонт прогноза h")
plt.ylabel("NRMSE(h) на нормированном ряде r")
plt.title("Свободный прогноз на test: накопление ошибки")
plt.grid(True)
plt.legend()
plt.tight_layout()
free_plot_path = OUTPUT_DIR / "free_forecast_nrmse_test.png"
plt.savefig(free_plot_path, dpi=160)


plt.figure(figsize=(11, 6))
plt.plot(np.arange(1, HORIZON + 1), new_true_future, label="Истинное будущее")
plt.plot(np.arange(1, HORIZON + 1), new_main_prediction, "--", label="Main MLP, seed=11")
plt.plot(np.arange(1, HORIZON + 1), new_ridge_prediction, "--", label="Ridge AR(64)")
plt.plot(np.arange(1, HORIZON + 1), new_constant_prediction, ":", label="Persistence")
plt.xlabel("Шаг прогноза")
plt.ylabel("Нормированное значение r")
plt.title("Независимая траектория: прогноз на 200 шагов")
plt.grid(True)
plt.legend()
plt.tight_layout()
self_check_plot_path = OUTPUT_DIR / "independent_trajectory_forecast.png"
plt.savefig(self_check_plot_path, dpi=160)

print(f"График NRMSE: {free_plot_path.resolve()}")
print(f"График независимой траектории: {self_check_plot_path.resolve()}")

if SHOW_PLOTS:
    plt.show()
else:
    plt.close("all")

print("\nЭксперимент завершён.")
