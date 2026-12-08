G = 6.67430e-11

class Body:
    def __init__(self, mass, x, y):
        self.mass = mass
        self.x = x
        self.y = y

    def getGravationalAcceleration(self, x, y):
        GtimesMass = G * self.mass
        return [
            GtimesMass * (self.x - x),
            GtimesMass * (self.y - y)
        ]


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
            other_body = self.bodies[j]
            gravitational_acceleration = other_body.getGravationalAcceleration(x, y)
            total_acceleration_x += gravitational_acceleration[0]
            total_acceleration_y += gravitational_acceleration[1]
            if j == i:
                j+=1
            j+=1

        return [
            total_acceleration_x,
            total_acceleration_y
        ]


