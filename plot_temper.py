import matplotlib.pyplot as plt
import numpy as np


def v(n, s):
    return np.exp(n * (s - 1) / (2 * s))

def f(tig, l, x, k, n):
    return 1 + tig * np.exp(-l) * (np.exp((1 - v(n, x + k * (1 - x) / v(n, x) ** 2)) * l) - 1)


tig_param = 0.65
cell_length = 0.7
thermal_conduct = 0.01
activ_temper = 14.66
start_temper = 1.1
last_cell = 100

eps = 1e-10

cells = last_cell + 1

temper = np.zeros(cells)
speed = np.zeros(cells)
time = np.zeros(cells)

temper[0] = start_temper
speed[0] = v(activ_temper, start_temper)

prev_temper = start_temper
current_time = 0
step_number = 1
burn = True
quench_temp = 1 - tig_param * np.exp(-cell_length)
while step_number < cells and burn:
    current_temper = f(tig_param, cell_length, prev_temper, thermal_conduct, activ_temper)

    if current_temper > quench_temp + eps:
        current_speed = v(activ_temper, current_temper)
        current_time += cell_length / current_speed

        temper[step_number] = current_temper
        speed[step_number] = current_speed
        time[step_number] = current_time

        prev_temper = current_temper
        step_number += 1
    else:
        burn = False

last_step = step_number - 1
print(f'last cell speed = {np.round(speed[last_step], 3)}')
print(f'last cell temperature = {np.round(temper[last_step], 2)}')

_, ax = plt.subplots(2, 2)
cell_ax = np.arange(0, step_number, 1)

ax[0, 0].plot(cell_ax, temper[:step_number])
ax[0, 0].set_xlabel('i')
ax[0, 0].set_ylabel(r'$\theta_i$')
ax[0, 0].set_title('Temperature')

ax[0, 1].plot(cell_ax, speed[:step_number])
ax[0, 1].set_xlabel('i')
ax[0, 1].set_ylabel(r'$v(\theta_i)$')
ax[0, 1].set_title('Speed')

ax[1, 0].plot(time[:step_number], cell_ax * cell_length)
ax[1, 0].set_xlabel('t')
ax[1, 0].set_ylabel(r'i $\times$ l')
ax[1, 0].set_title('Path')

ax[1, 1].scatter(speed[:step_number - 1], speed[1: step_number])
ax[1, 1].set_xlabel(r'$v(\theta_i)$')
ax[1, 1].set_ylabel(r'$v(\theta_{i + 1})$')
ax[1, 1].set_title('Speed mapping')

plt.tight_layout()
plt.show()
