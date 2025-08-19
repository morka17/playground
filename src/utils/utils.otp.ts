import crypto from 'crypto'


export const generateSecureOTP = (length: number): string => {
    const buffer = crypto.randomBytes(length)
    const otp = parseInt(buffer.toString('hex'), 16) % 1000000
    return otp.toString().padStart(length, '0')
  }