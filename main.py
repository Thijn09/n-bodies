import numpy as np
import taichi as ti

ti.init(arch=ti.gpu)

@ti.data_oriented
class Universe:
    def __init__(self, G: float, n: int, softening: float = 3.0):
        self.G = G
        self.n = n
        self.epsilon2 = softening ** 2

        self.position = ti.Vector.field(2, dtype=ti.f32, shape=n)
        self.velocity = ti.Vector.field(2, dtype=ti.f32, shape=n)
        self.mass = ti.field(dtype=ti.f32, shape=n)

        self.new_position = ti.Vector.field(2, dtype=ti.f32, shape=n)
        self.new_velocity = ti.Vector.field(2, dtype=ti.f32, shape=n)


    @ti.kernel
    def integrate(self, dt: ti.f32):
        for i in range(self.n):
            acceleration = ti.Vector([0.0, 0.0])
            for j in range(self.n):
                if i == j:
                    continue
                delta_position = self.position[j] - self.position[i]
                inverse_distance = ti.rsqrt(delta_position.norm_sqr() + self.epsilon2) # ti.rsqrt(x) is 1/√(x)
                inverse_distance3 = inverse_distance * inverse_distance * inverse_distance
                acceleration += self.G * self.mass[j] * inverse_distance3 * delta_position

            velocity = self.velocity[i] + acceleration * dt
            self.new_velocity[i] = velocity
            self.new_position[i] = self.position[i] + velocity * dt

    @ti.kernel
    def update_state(self):
        for i in range(self.n):
            self.position[i] = self.new_position[i]
            self.velocity[i] = self.new_velocity[i]

    def step(self, dt: ti.f32):
        self.integrate(dt)
        self.update_state()


N = 30000
universe = Universe(G=6.67430e-11, n=N)

rng = np.random.default_rng()
universe.position.from_numpy(rng.uniform(-1000.0, 1000.0, size=(N, 2)).astype(np.float32))
universe.velocity.from_numpy(rng.uniform(0.0, 0.0, size=(N, 2)).astype(np.float32))
universe.mass.from_numpy(rng.uniform(1e9, 1e9, size=N).astype(np.float32))

gui = ti.GUI(f"{N}-Body Simulation", res=(800, 800))

while gui.running:
    for _ in range(5):
        universe.step(dt=0.5)

    pos_np = universe.position.to_numpy()
    screen_pos = (pos_np + 1000.0) / 2000.0

    gui.circles(screen_pos, radius=1.5, color=0x66CCFF)
    gui.show()