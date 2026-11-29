import os
from locust import HttpUser, task, between, LoadTestShape


class StudentAppUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def home(self):
        self.client.get("/")

    @task
    def login(self):
        self.client.post(
            "/login",
            {
                "username": os.environ.get("APP_USERNAME", "admin"),
                "password": os.environ["APP_PASSWORD"]
            }
        )

    @task
    def search(self):
        self.client.get("/?search=student")


class StepLoadShape(LoadTestShape):

    stages = [
        {"duration": 2000, "users": 20,  "spawn_rate": 5},
        {"duration": 4000, "users": 50,  "spawn_rate": 5},
        {"duration": 6000, "users": 75,  "spawn_rate": 5},
        {"duration": 8000, "users": 100, "spawn_rate": 5},
        {"duration": 10000, "users": 150, "spawn_rate": 5},
    ]

    def tick(self):
        run_time = self.get_run_time()

        for stage in self.stages:
            if run_time < stage["duration"]:
                return (
                    stage["users"],
                    stage["spawn_rate"]
                )

        return None
