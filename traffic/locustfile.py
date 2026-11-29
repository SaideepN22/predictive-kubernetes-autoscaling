import os
from locust import HttpUser, task, between

class StudentAppUser(HttpUser):
    wait_time = between(1, 3)

    @task
    def home(self):
        self.client.get("/")

    @task
    def login(self):
        self.client.post("/login", {
            "username": os.environ.get("APP_USERNAME", "admin"),
            "password": os.environ["APP_PASSWORD"]
        })

    @task
    def search(self):
        self.client.get("/?search=student")
