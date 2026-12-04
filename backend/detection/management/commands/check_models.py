from django.apps import apps
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Show which of the 3 CNN models are loaded and whether the LLM (Ollama) is running."

    def handle(self, *args, **options):
        services = apps.get_app_config("detection")

        self.stdout.write("\nLeafCare models")
        for name, info in services.pipeline.status().items():
            if info["loaded"]:
                state = self.style.SUCCESS(f"loaded ({info['classes']} classes)")
            elif info["error"]:
                state = self.style.ERROR(f"DEMO MODE - could not load: {info['error']}")
            else:
                state = self.style.WARNING("DEMO MODE - model file not found")
            self.stdout.write(f"  {name:<8} {info['file']:<26} {state}")

        advisor = services.advisor
        if advisor.is_available():
            llm_state = self.style.SUCCESS("running")
        else:
            llm_state = self.style.WARNING("NOT running (page will use local disease info)")
        self.stdout.write(f"  {'llm':<8} {advisor.model:<26} {llm_state}\n")
