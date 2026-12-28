from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, List


# =====================================================================
# 1. ОБ'ЄКТНА МОДЕЛЬ (COOL / ООП)
#    Додано: Абстрактний клас, Інкапсуляція, Спадкування, Поліморфізм
# =====================================================================

class Firearm(ABC):
    """
    Абстрактний базовий клас (аналог (role abstract) у CLIPS COOL).
    Реалізує інкапсуляцію (приховані слоти) та спільний інтерфейс для поліморфізму.
    """
    def __init__(self, name: str, safety: str = "on", hammer: str = "down",
                 chamber: int = 0, rounds: int = 0):
        self.name = name
        # Інкапсульовані (приватні) слоти — змінюються лише через методи/обробники
        self._safety = safety
        self._hammer = hammer
        self._chamber = chamber
        self._rounds = rounds

    # Геттери (аналог read-only доступу для зіставлення в правилах LHS)
    @property
    def safety(self) -> str:
        return self._safety

    @property
    def hammer(self) -> str:
        return self._hammer

    @property
    def chamber(self) -> int:
        return self._chamber

    @property
    def rounds(self) -> int:
        return self._rounds

    # Спільний обробник повідомлення (усі нащадки успадковують його)
    def set_safety(self, on_off: str) -> None:
        if on_off not in ("on", "off"):
            raise ValueError("safety може бути лише 'on' або 'off'")
        self._safety = on_off
        if on_off == "on":
            self._hammer = "down"

    # Поліморфні методи, які кожен підклас реалізує по-своєму
    @abstractmethod
    def clear(self) -> None:
        pass

    @abstractmethod
    def rack(self) -> None:
        pass

    @abstractmethod
    def fire(self) -> bool:
        pass

    def ppinstance(self) -> str:
        """Аналог (ppinstance) у CLIPS COOL — вивід поточного стану слотів."""
        return (f"[{self.name}] ({self.__class__.__name__}) "
                f"safety={self._safety}, hammer={self._hammer}, "
                f"chamber={self._chamber}, rounds={self._rounds}")


class Pistol(Firearm):
    """
    Конкретний клас пістолета (прямий відповідник defclass pistol з Лаб 7-8).
    """
    def __init__(self, name: str, safety: str = "on", slide: str = "forward",
                 hammer: str = "down", chamber: int = 0,
                 magazine: str = "out", rounds: int = 6):
        super().__init__(name, safety=safety, hammer=hammer,
                         chamber=chamber, rounds=rounds)
        self._slide = slide
        self._magazine = magazine

    @property
    def slide(self) -> str:
        return self._slide

    @property
    def magazine(self) -> str:
        return self._magazine

    # Обробник clear
    def clear(self) -> None:
        self._chamber = 0
        print(f"    -> ppinstance: {self.ppinstance()}")

    # Обробник drop (вийняти обойму)
    def drop(self) -> None:
        self._magazine = "out"

    # Обробник seat (вставити обойму)
    def seat(self) -> None:
        self._magazine = "in"

    # Поліморфний обробник rack (досилання патрона затвором)
    def rack(self) -> None:
        if self._rounds > 0:
            self._chamber = 1
            self._rounds -= 1
            self._slide = "forward"
        else:
            self._chamber = 0
            self._slide = "back"

    # Поліморфний обробник fire (повертає TRUE/FALSE)
    def fire(self) -> bool:
        if self._chamber == 1 and self._safety == "off":
            print("\n    BANG!\n")
            self._chamber = 0  # після пострілу гільза екстрагується
            return True
        else:
            print("\n    click\n")
            return False

    def ppinstance(self) -> str:
        return (f"[{self.name}] (Pistol) safety={self._safety}, slide={self._slide}, "
                f"hammer={self._hammer}, chamber={self._chamber}, "
                f"magazine={self._magazine}, rounds={self._rounds}")


class Revolver(Firearm):
    """
    ДОДАНО ЗА ПІДРУЧНИКОМ (Спадкування + Поліморфізм):
    Другий підклас у тій самій ієрархії Firearm.
    Револьвер не має затвора (slide) і знімної обойми (magazine) — замість них барабан.
    Проте він відповідає на ті самі повідомлення (clear, rack, fire).
    """
    def __init__(self, name: str, safety: str = "on", hammer: str = "down",
                 chamber: int = 0, rounds: int = 5):
        super().__init__(name, safety=safety, hammer=hammer,
                         chamber=chamber, rounds=rounds)

    def clear(self) -> None:
        self._chamber = 0
        print(f"    -> ppinstance (барабан відкинуто і перевірено): {self.ppinstance()}")

    def rack(self) -> None:
        # У револьвері замість пересмикування затвора — прокручування барабана / взвод курка
        if self._rounds > 0:
            self._chamber = 1
            self._rounds -= 1
            self._hammer = "back"
        else:
            self._chamber = 0
            self._hammer = "down"

    def fire(self) -> bool:
        if self._chamber == 1 and self._safety == "off":
            print("\n    BOOM! (Revolver shot)\n")
            self._chamber = 0
            self._hammer = "down"
            return True
        else:
            print("\n    click (empty cylinder)\n")
            return False


# =====================================================================
# 2. ШАБЛОН ЗАВДАННЯ (аналог deftemplate range-test)
# =====================================================================

@dataclass
class RangeTest:
    target_name: str
    check: str = "no"
    fired: str = "no"


# =====================================================================
# 3. ПРАВИЛА ТА МАШИНА ВИСНОВКУ (аналог defrule + механізм пояснень)
# =====================================================================

@dataclass
class Rule:
    name: str
    condition: Callable[[Firearm, RangeTest], bool]
    action: Callable[[Firearm, RangeTest], str]
    description: str


class OOExpertSystem:
    """
    Машина логічного висновку, що поєднує продукційні правила з ієрархією об'єктів.
    На відміну від Лаб 7-8, правила застосовуються до БУДЬ-ЯКОГО об'єкта класу Firearm
    та його підкласів (Pistol, Revolver), а також ведеться журнал пояснення рішень.
    """
    def __init__(self):
        self.rules: List[Rule] = []
        self.explanation_log: List[str] = []

    def add_rule(self, rule: Rule) -> None:
        self.rules.append(rule)

    def run(self, instances: List[Firearm], max_steps: int = 30) -> None:
        tasks = {obj.name: RangeTest(target_name=obj.name) for obj in instances}

        for obj in instances:
            print("=" * 70)
            print(f"Початок циклу для об'єкта: {obj.ppinstance()}")
            print("=" * 70)
            task = tasks[obj.name]
            step = 0

            while step < max_steps:
                fired_any = False
                for rule in self.rules:
                    if rule.condition(obj, task):
                        step += 1
                        msg = rule.action(obj, task)
                        log_entry = (f"Крок {step} | [{obj.name}] | Правило '{rule.name}': "
                                     f"{rule.description} -> {msg}")
                        self.explanation_log.append(log_entry)
                        print(f"  {log_entry}")
                        fired_any = True
                        break  # у кожному циклі спрацьовує одне правило (як у CLIPS)
                if not fired_any:
                    print(f"  [Завершено] Більше немає активованих правил для [{obj.name}].")
                    break

    def print_explanation(self) -> None:
        print("\n" + "=" * 70)
        print("ПІДСИСТЕМА ПОЯСНЕННЯ РІШЕНЬ (Trace / Explanation):")
        print("=" * 70)
        for line in self.explanation_log:
            print(line)


# =====================================================================
# 4. НАПОВНЕННЯ БАЗИ ПРАВИЛ (з Лаб 7-8 + узагальнення на ієрархію класів)
# =====================================================================

def build_expert_system() -> OOExpertSystem:
    es = OOExpertSystem()

    # correct1: Якщо не перевірено і знято з запобіжника -> поставити на запобіжник
    es.add_rule(Rule(
        name="correct1",
        condition=lambda obj, t: t.check == "no" and obj.safety == "off",
        action=lambda obj, t: (obj.set_safety("on"), "send safety on")[1],
        description="Небезпечний стан перед перевіркою"
    ))

    # correct2: Тільки для Pistol (бо тільки в нього є знімна обойма magazine)
    es.add_rule(Rule(
        name="correct2",
        condition=lambda obj, t: (
            isinstance(obj, Pistol) and t.check == "no"
            and obj.safety == "on" and obj.magazine == "in"
        ),
        action=lambda obj, t: (obj.drop(), "send drop")[1],
        description="Обойма вставлена перед перевіркою"
    ))

    # check: Узагальнене правило для будь-якого Firearm
    es.add_rule(Rule(
        name="check",
        condition=lambda obj, t: (
            t.check == "no" and obj.safety == "on"
            and (not isinstance(obj, Pistol) or obj.magazine == "out")
        ),
        action=lambda obj, t: (obj.clear(), setattr(t, "check", "yes"), "send clear; check=yes")[2],
        description="Перевірка та очищення патронника"
    ))

    # mag-in: Тільки для Pistol
    es.add_rule(Rule(
        name="mag-in",
        condition=lambda obj, t: (
            isinstance(obj, Pistol) and t.fired == "no" and t.check == "yes"
            and obj.safety == "on" and obj.magazine == "out"
        ),
        action=lambda obj, t: (obj.seat(), "send seat")[1],
        description="Вставляння обойми перед стрільбою"
    ))

    # load: Поліморфне правило (для Pistol — затвор, для Revolver — барабан)
    es.add_rule(Rule(
        name="load",
        condition=lambda obj, t: (
            t.fired == "no" and t.check == "yes" and obj.chamber == 0
            and (not isinstance(obj, Pistol) or obj.magazine == "in")
        ),
        action=lambda obj, t: (obj.rack(), f"send rack (rounds={obj.rounds})")[1],
        description="Досилання патрона в патронник"
    ))

    # ready: Зняття з запобіжника
    es.add_rule(Rule(
        name="ready",
        condition=lambda obj, t: t.fired == "no" and obj.chamber == 1 and obj.safety == "on",
        action=lambda obj, t: (obj.set_safety("off"), "send safety off")[1],
        description="Готовність до пострілу"
    ))

    # fire: Поліморфний виклик fire() з аналізом поверненого значення TRUE/FALSE
    def fire_action(obj: Firearm, t: RangeTest) -> str:
        result = obj.fire()
        if result:
            t.fired = "yes"
            return "send fire -> TRUE (fired=yes)"
        return "send fire -> FALSE"

    es.add_rule(Rule(
        name="fire",
        condition=lambda obj, t: t.fired == "no" and obj.safety == "off",
        action=fire_action,
        description="Виконання пострілу"
    ))

    # unready: Повернення в похідне положення — запобіжник ON
    es.add_rule(Rule(
        name="unready",
        condition=lambda obj, t: t.fired == "yes" and obj.safety == "off",
        action=lambda obj, t: (obj.set_safety("on"), "send safety on")[1],
        description="Постановка на запобіжник після стрільби"
    ))

    # drop: Тільки для Pistol — вийняти обойму
    es.add_rule(Rule(
        name="drop",
        condition=lambda obj, t: (
            isinstance(obj, Pistol) and t.fired == "yes"
            and obj.safety == "on" and obj.magazine == "in"
        ),
        action=lambda obj, t: (obj.drop(), "send drop")[1],
        description="Виймання обойми після стрільби"
    ))

    # unload: Очищення патронника після стрільби
    es.add_rule(Rule(
        name="unload",
        condition=lambda obj, t: (
            t.fired == "yes" and obj.safety == "on" and obj.chamber == 1
            and (not isinstance(obj, Pistol) or obj.magazine == "out")
        ),
        action=lambda obj, t: (obj.clear(), "send clear (final)")[1],
        description="Розряджання патронника"
    ))

    return es


# =====================================================================
# 5. ЗАПУСК ДЕМОНСТРАЦІЇ
# =====================================================================

if __name__ == "__main__":
    # Створюємо екземпляри різних класів однієї ієрархії
    ppk = Pistol(
        name="PPK",
        safety="on",
        slide="forward",
        hammer="down",
        chamber=0,
        magazine="out",
        rounds=6
    )

    # Для демонстрації спадкування та поліморфізму додаємо Revolver
    colt = Revolver(
        name="Colt_Python",
        safety="off",  # навмисно неправильний початковий стан, щоб спрацювало correct1
        hammer="down",
        chamber=0,
        rounds=5
    )

    expert_system = build_expert_system()
    expert_system.run([ppk, colt])
    expert_system.print_explanation()