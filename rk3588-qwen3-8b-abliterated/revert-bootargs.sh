#!/bin/bash
# Restores the original /boot/fnEnv.txt (removes iommu.passthrough) and reboots.
BK=$(ls -1t /boot/fnEnv.txt.bak-* 2>/dev/null | head -1)
[ -z "$BK" ] && { echo 'no backup found'; exit 1; }
sudo cp -a "$BK" /boot/fnEnv.txt
sudo sed -i '/^extraargs=iommu.passthrough=1/d' /boot/fnEnv.txt
echo "reverted from $BK:"; cat /boot/fnEnv.txt
echo 'run: sudo systemctl reboot'
