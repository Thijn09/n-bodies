G = 6.67430e-11

class Universe:
    def __init__(self, G, bodies: list[Body]):
        self.G = G
        self.bodies = bodies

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



