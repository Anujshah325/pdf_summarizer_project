from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("summarizer_app", "0002_grounding")]

    operations = [
        migrations.AddField(
            model_name="summary",
            name="owner",
            field=models.CharField(blank=True, db_index=True, default="", max_length=64),
        ),
    ]
