# %%
import numpy as np
import torch
import torch.nn as nn

import matplotlib.pyplot as plt

def plot_signals(signals, t_axis = None, labels=None, points=None, pointlabels=None):
    fig, ax = plt.subplots()
    for s, sig in enumerate(signals):
        if t_axis is None:
            t_axis = np.linspace(0.,1., num=len(sig), endpoint=True)
        ax.plot(t_axis, sig, label=labels[s])
    if points is not None:
        for p, pts in enumerate(points):
            ax.scatter(pts[0], pts[1], marker='x', label=pointlabels[p])
    if labels is not None or pointlabels is not None: ax.legend()
    plt.show()

# %%
class RLC_solver:

    def __init__(self, R, L, C, dt, params=None):
        self.dt = dt
        self.alpha = R/L/2.
        self.omega0 = 1/np.sqrt(L*C)  # eigenfrequency
        self.omegaD = np.sqrt(self.omega0**2-self.alpha**2)
        self.c1 = self.dt*self.alpha
        self.c2 = (self.dt*self.omega0)**2
        self.c3 = L/self.dt
        self.c4 = R + self.c3
        self.R = R
        self.L = L
        self.C = C

    def start_iterations(self, i0, Uc):
        """
        Uc = initial voltage on capacitor:
        I R + L dI/dt - Uc = 0

        - discretization:
        I_t R + (I_t - It-1)/dt L - Uc = 0

        - relation for I_t:
        I_t = (It-1 L/dt + Uc)/(R + l/dt)

        """

        return (i0*self.c3 + Uc)/self.c4

    def f(self, im1, i0):
        """
        A nice review on RLC circuit:
        https://esezam.okno.pw.edu.pl/mod/book/tool/print/index.php?id=26

        - RLC in a language of 2nd order differential equation describing capacitor discharge
        d^2I/dt2 + R/L dI/dt + I/(LC) = 0

        - discretization = replacing derivatives by finite differences:
        (Rdt/L/2 + 1) I_t+1 + (dt^2/L/C-2) I_t - (Rdt/L/2 - 1) I_t-1  = 0

        - thus, numerical recipe is:
        I_t+1 = (Rdt/L/2 - 1)/(Rdt/L/2 + 1) I_t-1 - (dt^2/L/C-2)/(Rdt/L/2 + 1) I_t

        """
        return im1*(self.c1-1.)/(self.c1+1.) - i0*(self.c2-2.)/(self.c1+1.)

    def V_l(self, it, mode='sim'):
        if mode == 'pred':
            self.params = torch.tensor(self.params).cpu().numpy()
        vl = [self.L(it[t+1], *self.params)*(it[t+2]-it[t])/self.dt/2. for t in range(len(it)-2)]
        return np.concatenate(([vl[0]], vl, [vl[-1]]))

    def step(self, im1, i0):
        return i0, self.f(im1, i0)

    def run_simulation(self, initial_cond, no_steps=1000):
        [im1, i0] = initial_cond
        it = [im1,i0]
        # iterate subseqent time-steps
        for _ in range(no_steps):
            im1, i0 = self.step(im1, i0)
            it.append(im1)
        return np.array(it)

    def LinearRLC_solution(self, no_steps=1000):
        return np.array([np.sin(self.omegaD*it*self.dt)*np.exp(-self.alpha*it*self.dt) for it in range(no_steps+2)])


# %%
# let's start with numerical solution
dt = 1.e-2
solver = RLC_solver(.1, 1., 1., dt)

im1 = 0.
Uc0 = 2.
no_timesteps = 2000
i0 = solver.start_iterations(im1, Uc0)
it = solver.run_simulation([im1, i0], no_steps=no_timesteps)
it_analytic = solver.LinearRLC_solution(no_steps=no_timesteps)

plot_signals([it, it_analytic*2.],
                  labels = ['numerics', 'analytics'],
                  t_axis = np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True))

# %%
# define NN estimator
def build_mlp(layer_sizes=[1,256,128,64,32,1], regularization=None, activation='tanh', output='linear', dropout_rate=0.2):

    layers = []
    for i in range(len(layer_sizes) - 2):
        linear_layer = nn.Linear(layer_sizes[i], layer_sizes[i+1])

        # assign most suitable initialization for activation functions
        if activation == 'relu':
            nn.init.kaiming_normal_(linear_layer.weight,
                                    mode='fan_in', nonlinearity='relu')
        elif activation == 'tanh':
            nn.init.xavier_uniform_(linear_layer.weight)
        else:
            nn.init.kaiming_normal_(linear_layer.weight,
                                    mode='fan_in', nonlinearity='leaky_relu')
        # Add the initialized linear layer to the model
        layers.append(linear_layer)

        if regularization == 'batch_normalization':
            layers.append(nn.BatchNorm1d(layer_sizes[i+1]))
        elif regularization == 'dropout':
            layers.append(nn.Dropout(p=dropout_rate))

        if activation == 'relu':
            layers.append(nn.ReLU())
        elif activation == 'tanh':
            layers.append(nn.Tanh())
        else:
            layers.append(nn.LeakyReLU())

    linear_layer = nn.Linear(layer_sizes[-2], layer_sizes[-1])
    nn.init.xavier_uniform_(linear_layer.weight)
    layers.append(linear_layer)
    if output == 'lrelu':
        layers.append(nn.LeakyReLU())
    elif output == 'tanh':
        layers.append(nn.Tanh())
    #layers.append(nn.Softmax(dim=1))
    model = nn.Sequential(*layers)
    return model

class NN_solver:

    def __init__(self, predictor, solver, data, collocation_points):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.predictor = predictor.to(self.device)
        self.solver = solver
        self.data_points = torch.from_numpy(data[0]).to(torch.float32).view(-1,1).to(self.device)
        self.data_values = torch.from_numpy(data[1]).to(torch.float32).view(-1,1).to(self.device)
        self.collocation_points = torch.from_numpy(collocation_points).to(torch.float32).view(-1,1).requires_grad_(True).to(self.device)

    def ip_nn(self, t):
        im1 = self.predictor(t-self.solver.dt) #self.solver.dt)#torch.tensor(self.solver.dt))
        i0 = self.predictor(t)
        return self.solver.f(im1, i0)

    def f_nn(self, t):
        # compare prediction obrained using ip_nn and direct nn prediction for t+1
        t = t * self.solver.dt
        ip = self.ip_nn(t)
        return self.predictor(t+self.solver.dt) - ip

    def f_nn0(self, t):
        t = t * self.solver.dt
        tp = t+dt
        tm = t-dt
        i = self.predictor(t)
        ip = self.predictor(tp)
        im = self.predictor(tm)
        didt = (ip - im)/dt/2.
        di2dt2 = (ip - i*2. + im)/dt/dt
        return di2dt2 + didt*self.solver.R/self.solver.L + i/(self.solver.L*self.solver.C)

    def f_nn1(self, t):
        t = t * self.solver.dt
        i = self.predictor(t)
        didt = self.grad(i, t)[0]
        di2dt2 = self.grad(didt, t)[0]
        return di2dt2 + didt*self.solver.R/self.solver.L + i/(self.solver.L*self.solver.C)

    def grad(self, outputs, inputs):
        """Computes the partial derivative of
        an output with respect to an input."""
        return torch.autograd.grad(
            outputs,
            inputs,
            grad_outputs=torch.ones_like(outputs),
            create_graph=True
        )

    def make_predictions(self, t):
        t = torch.from_numpy(t).to(torch.float32).view(-1,1).to(self.device)
        self.predictor.eval()
        with torch.no_grad():
            return self.predictor(t).cpu().numpy()

class Training:

    def __init__(self, nn_solver, no_epochs, lr, physics_loss=True):
        self.nn_solver = nn_solver
        self.no_epochs = no_epochs
        self.datalossF = nn.MSELoss()
        self.physics_loss = physics_loss
        self.optimizer = torch.optim.Adam(self.nn_solver.predictor.parameters(), lr=lr)

    def training_loop(self):

        store_loss = []
        for epoch in range(self.no_epochs):
            self.nn_solver.predictor.train()
            self.optimizer.zero_grad()
            physicsL = self.nn_solver.f_nn0(self.nn_solver.collocation_points).square().sum()
            dataL = self.datalossF(self.nn_solver.predictor(self.nn_solver.data_points*self.nn_solver.solver.dt),
                                   self.nn_solver.data_values)
            loss = dataL*len(self.nn_solver.collocation_points)
            if self.physics_loss:
                loss += physicsL
            loss.backward()
            self.optimizer.step()
            store_loss.append(loss.item())

            if epoch % 1000 == 0:
                print(f"Epoch [{epoch}/{self.no_epochs}], Data Loss: {dataL:.5f}, Physics Loss: {physicsL:.5f}")

        #self.plot_prediction()
        plt.plot(store_loss[500:])
        plt.yscale('log')
        plt.title('Loss')
        plt.show()


# %%
# now define NN solver
data_points = np.array([0,10,50,100,200,300,400,500,700,1000])
data_values = it[data_points]
no_collocation_points = 100
collocation_points = np.sort(np.random.uniform(1, no_timesteps+1, no_collocation_points))
solver_nn = NN_solver(predictor=build_mlp(),
                               solver=solver,
                               data=[data_points, data_values],
                               collocation_points=collocation_points)

# %%
train_nn = Training(solver_nn, no_epochs=10000, lr=1.e-3, physics_loss=False)
train_nn.training_loop()

# %%
pred_NN = solver_nn.make_predictions(np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True))
plot_signals([it, pred_NN],
             labels = ['numerics', 'neural'],
             t_axis = np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True),
             points = [[data_points*dt, data_values]],
             pointlabels = ['data points'])

# %%
no_data_points = 25
data_points = np.sort(np.random.randint(1, no_timesteps/2, no_data_points))
data_values = it[data_points]
no_collocation_points = 100
collocation_points = np.sort(np.random.uniform(1, no_timesteps+1, no_collocation_points))
solver_nn = NN_solver(predictor=build_mlp(),
                               solver=solver,
                               data=[data_points, data_values],
                               collocation_points=collocation_points)

# %%
train_nn = Training(solver_nn, no_epochs=10000, lr=1.e-3, physics_loss=False)
train_nn.training_loop()

# %%
pred_NN = solver_nn.make_predictions(np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True))
plot_signals([it, pred_NN],
             labels = ['numerics', 'neural'],
             t_axis = np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True),
             points = [[data_points*dt, data_values]],
             pointlabels = ['data points'])

# %%
# now define PINN solver
data_points = np.array([0,10,50,100,200,300,400,500,700,1000])
data_values = it[data_points]
no_collocation_points = 100
collocation_points = np.sort(np.random.uniform(1, no_timesteps+1, no_collocation_points))
solver_nn = NN_solver(predictor=build_mlp(),
                               solver=solver,
                               data=[data_points, data_values],
                               collocation_points=collocation_points)

# train NN predictor
train_nn = Training(solver_nn, no_epochs=20000, lr=1.e-3, physics_loss=True)
train_nn.training_loop()

# %%
pred_PINN = solver_nn.make_predictions(np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True))
plot_signals([it, pred_PINN],
             labels = ['numerics', 'PINN'],
             t_axis = np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True),
             points = [[data_points*dt, data_values], [collocation_points*dt, np.zeros(len(collocation_points))]],
             pointlabels = ['data points', 'collocation points'])

# %%
# now define PINN solver
data_points = np.array([0,50,100])
data_values = it[data_points]
no_collocation_points = 100
collocation_points = np.sort(np.random.uniform(1, no_timesteps+1, no_collocation_points))
solver_nn = NN_solver(predictor=build_mlp(),
                               solver=solver,
                               data=[data_points, data_values],
                               collocation_points=collocation_points)

# train NN predictor
train_nn = Training(solver_nn, no_epochs=20000, lr=1.e-3, physics_loss=True)
train_nn.training_loop()

# %%
pred_PINN = solver_nn.make_predictions(np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True))
plot_signals([it, pred_PINN],
             labels = ['numerics', 'PINN'],
             t_axis = np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True),
             points = [[data_points*dt, data_values], [collocation_points*dt, np.zeros(len(collocation_points))]],
             pointlabels = ['data points', 'collocation points'])

# %%
# now define PINN solver
data_points = np.array([0,10,50,100,200,300,400,500,700,1000])
data_values = it[data_points]
no_collocation_points = 20
collocation_points = np.sort(np.random.uniform(1, no_timesteps+1, no_collocation_points))
solver_nn = NN_solver(predictor=build_mlp(),
                               solver=solver,
                               data=[data_points, data_values],
                               collocation_points=collocation_points)

# train NN predictor
train_nn = Training(solver_nn, no_epochs=20000, lr=1.e-3, physics_loss=True)
train_nn.training_loop()

# %%
pred_PINN = solver_nn.make_predictions(np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True))
plot_signals([it, pred_PINN],
             labels = ['numerics', 'PINN'],
             t_axis = np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True),
             points = [[data_points*dt, data_values], [collocation_points*dt, np.zeros(len(collocation_points))]],
             pointlabels = ['data points', 'collocation points'])

# %%
class Schroedinger_solver:

    def __init__(self, dx, dt):
        self.dx = dx
        self.dt = dt
        self.c1 = self.dt/self.dx/self.dx

    def start_iterations(self, R00, R10, R20, I00, I10, I20):
        """
        set first time-step using Euler method

        - discretization is very similar
        R_x,t = R_x,t-1 + dt/dx/dx/2(I_x+t,t-1 - 2I_x,t-1 + I_x-1,t-1)
        I_x,t = I_x,t-1 - dt/dx/dx/2(R_x+1,t-1 - 2R_x,t-1 + R_x-1,t-1)

        Naming convention
        f00 = f_x-1,t-1
        f10 = f_x,t-1
        f20 = f_x+1,t-1
        f01 = f_x-1,t
        f11 = f_x,t
        f21 = f_x+1,t

        """
        return R10 - self.c1/2*(I20 - I10*2 + I00), I10 + self.c1/2*(R20 - R10*2 + R00)

    def f(self, R10, R01, R11, R21, I10, I01, I11, I21):
        """
        iterative  procedure (Askar-Cakmak)

        """
        return R10 - self.c1*(I21 - I11*2 + I01), I10 + self.c1*(R21 - R11*2 + R01)

    def run_simulation(self, initial_cond, no_space_steps=40, no_time_steps=100):
        psi_r = np.zeros((no_space_steps+1, no_time_steps+1))
        psi_i = np.zeros((no_space_steps+1, no_time_steps+1))
        # initial conditions
        psi_r[:,0] = initial_cond[0]
        psi_i[:,0] = initial_cond[1]
        # start iteration using Euler:
        for ix in range(1, no_space_steps):
            psi_r[ix,1], psi_i[ix,1] = self.start_iterations(psi_r[ix-1,0], psi_r[ix,0], psi_r[ix+1,0],
                                                             psi_i[ix-1,0], psi_i[ix,0], psi_i[ix+1,0])
        # iterate subseqent time-steps
        for it in range(2, no_time_steps+1):
            # iterate space-steps
            for ix in range(1, no_space_steps):
                psi_r[ix,it], psi_i[ix,it] = self.f(psi_r[ix,it-2], psi_r[ix-1,it-1], psi_r[ix,it-1], psi_r[ix+1,it-1],
                                                    psi_i[ix,it-2], psi_i[ix-1,it-1], psi_i[ix,it-1], psi_i[ix+1,it-1])
        return psi_r, psi_i


# %%
# let's start with numerical solution

dx = 2.5e-2
dt = 3.e-4
no_space_steps = 40
no_time_steps = 200
solver = Schroedinger_solver(dx, dt)
# initial conditions: Gaussian wave-packet
x = np.linspace(-0.5, 0.5, num=no_space_steps+1)
psi_r0 = np.exp(-x*x/0.02)
#psi_r0 = np.exp(-(x-0.2)*(x-0.2)/0.02)+np.exp(-(x+0.2)*(x+0.2)/0.02)
psi_r0 /= np.sqrt(np.sum(psi_r0*psi_r0))  # normalization
psi_i0 = np.zeros_like(psi_r0)

# iterate
psi_r, psi_i = solver.run_simulation([psi_r0, psi_i0], no_space_steps, no_time_steps)
# plot solution

fig, ax = plt.subplots()
ax.set_xlabel("time steps")
ax.set_ylabel("x")
ax.imshow(psi_r*psi_r+psi_i*psi_i)
