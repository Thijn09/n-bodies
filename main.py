import random
import math

class Body:
    def __init__(self, mass, x, y):
        self.mass = mass
        self.x = x
        self.y = y

    def getGravationalAcceleration(self, G, x, y):
        dx = self.x - x
        dy = self.y - y
        distance = math.hypot(dx, dy)

        if distance == 0:
            return [0.0, 0.0]
            
        factor = (G * self.mass) / (distance ** 3)
        return [factor * dx, factor * dy]


class Universe:
    def __init__(self, G, bodies: list[Body]):
        self.G = G
        self.bodies = bodies

    def getGravitationalAccelerationOf(self, i):
        current_body = self.bodies[i]
        x = current_body.x
        y = current_body.y

        total_acceleration_x = 0
        total_acceleration_y = 0

        j = 0
        while (j < len(self.bodies)):
            if j == i:
                j+=1
                continue
            other_body = self.bodies[j]
            gravitational_acceleration = other_body.getGravationalAcceleration(self.G, x, y)
            total_acceleration_x += gravitational_acceleration[0]
            total_acceleration_y += gravitational_acceleration[1]
            j+=1

        return [
            total_acceleration_x,
            total_acceleration_y
        ]


bodies = []
for i in range(20):
    x = random.uniform(-1000,1000)
    y = random.uniform(-1000,1000)
    mass = random.uniform(1e2,1e9)
    bodies.append(Body(200, x, y))

universe = Universe(6.67430e-11, bodies)


