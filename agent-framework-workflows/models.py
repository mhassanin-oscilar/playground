from pydantic import BaseModel

class Person(BaseModel):
    name: str
    age: int

class Salary(BaseModel):
    amount: float
    currency: str
    person: Person

class Manager(BaseModel):
    name: str
    department: str

class Employee(BaseModel):
    name: str
    department: str