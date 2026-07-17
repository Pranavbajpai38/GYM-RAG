"""Generate the QR code customers scan to start chatting with the gym bot.

Scanning the QR opens WhatsApp to the Twilio sandbox number with the "join <code>" message
pre-filled, so the customer joins the sandbox in one tap. After they send it, they can ask
questions and the bot replies.
"""

import os
from urllib.parse import quote

import qrcode
from dotenv import load_dotenv

load_dotenv()

OUTPUT = "gym_qr.png"


def build_link() -> str:
    number = os.getenv("TWILIO_SANDBOX_NUMBER", "+14155238886").lstrip("+").replace(" ", "")
    join_code = os.getenv("TWILIO_JOIN_CODE", "join example-code")
    return f"https://wa.me/{number}?text={quote(join_code)}"


def main() -> None:
    link = build_link()
    qrcode.make(link).save(OUTPUT)
    gym_name = os.getenv("GYM_NAME", "the gym")
    print(f"QR code for {gym_name} saved to {OUTPUT}")
    print(f"Encoded link: {link}")
    print("\nScan it with a phone camera — WhatsApp opens with the join message pre-filled.")
    print("Send that message once to join the sandbox, then ask any question.")


if __name__ == "__main__":
    main()
